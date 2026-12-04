/*******************************************************************************
    Node-level gmem control device ABI (ADR-0001 P1).

    Mirrors the daemon's Rust DevGmemctl (gpu-control-plane/src/swap.rs): magic
    0xB7, nr 1/2/3, _IOWR, params 72/80/48 bytes (natural x86-64 layout). The two
    MUST stay in lockstep; the abiVersion + reserved fields let a size/number
    mismatch fail cleanly rather than overrun (the #82/#83 lesson).
*******************************************************************************/

#ifndef __UVM_GMEMCTL_H__
#define __UVM_GMEMCTL_H__

#include "nvtypes.h"
#include "nvstatus.h"
#include <linux/ioctl.h>

#define UVM_GMEMCTL_MAGIC  0xB7
#define UVM_GMEMCTL_ABI_V1 1

typedef struct
{
    NvU32     abiVersion;   // IN  = UVM_GMEMCTL_ABI_V1
    NvU32     pad0;
    NvU64     groupId;      // IN
    NvU64     limit;        // IN  0 = uncapped
    NvU64     floor;        // IN  protected device-resident floor
    NvU64     reserved[4];  // IN  must be 0
    NV_STATUS rmStatus;     // OUT
    NvU32     pad1;
} UVM_GMEMCTL_SET_GROUP_LIMIT_PARAMS;   // 72 bytes

typedef struct
{
    NvU32     abiVersion;   // IN
    NvU32     pad0;
    NvU64     groupId;      // IN
    NvU64     limit;        // OUT
    NvU64     floor;        // OUT
    NvU64     resident;     // OUT
    NvU64     evicted;      // OUT  cumulative
    NvU64     swapped;      // OUT  currently-on-host
    NvU64     reserved[2];
    NV_STATUS rmStatus;     // OUT
    NvU32     pad1;
} UVM_GMEMCTL_READ_GROUP_PARAMS;        // 80 bytes

typedef struct
{
    NvU32     abiVersion;   // IN
    NvU32     max;          // IN  capacity of the ids[] the caller provides
    NvU32     count;        // OUT groups present (may exceed max; caller retries)
    NvU32     pad0;
    NvU64     idsUserPtr;   // IN  __user NvU64[max]
    NvU64     reserved[2];
    NV_STATUS rmStatus;     // OUT
    NvU32     pad1;
} UVM_GMEMCTL_LIST_GROUPS_PARAMS;       // 48 bytes

typedef struct
{
    NvU32     abiVersion;   // IN  = UVM_GMEMCTL_ABI_V1
    NvU32     pad0;
    NvU64     groupId;      // IN
    NvU64     reserved[3];  // IN  must be 0
    NV_STATUS rmStatus;     // OUT NV_OK, NV_ERR_OBJECT_NOT_FOUND, or NV_ERR_IN_USE
                            //     while a va_space is still enrolled
    NvU32     pad1;
} UVM_GMEMCTL_FORGET_GROUP_PARAMS;      // 48 bytes

// Pin the wire layout: these sizes are the contract with the Rust DevGmemctl, and
// must be identical for 32- and 64-bit callers since compat_ioctl reuses the 64-bit
// handler (all fields are fixed-width NvU32/NvU64, so they are).
_Static_assert(sizeof(UVM_GMEMCTL_SET_GROUP_LIMIT_PARAMS) == 72, "gmemctl SET params must be 72 bytes");
_Static_assert(sizeof(UVM_GMEMCTL_READ_GROUP_PARAMS) == 80, "gmemctl READ params must be 80 bytes");
_Static_assert(sizeof(UVM_GMEMCTL_LIST_GROUPS_PARAMS) == 48, "gmemctl LIST params must be 48 bytes");
_Static_assert(sizeof(UVM_GMEMCTL_FORGET_GROUP_PARAMS) == 48, "gmemctl FORGET params must be 48 bytes");

#define UVM_GMEMCTL_SET_GROUP_LIMIT _IOWR(UVM_GMEMCTL_MAGIC, 1, UVM_GMEMCTL_SET_GROUP_LIMIT_PARAMS)
#define UVM_GMEMCTL_READ_GROUP      _IOWR(UVM_GMEMCTL_MAGIC, 2, UVM_GMEMCTL_READ_GROUP_PARAMS)
#define UVM_GMEMCTL_LIST_GROUPS     _IOWR(UVM_GMEMCTL_MAGIC, 3, UVM_GMEMCTL_LIST_GROUPS_PARAMS)
// Free a group with no enrolled va_space. A group with members is freed by the
// kernel itself when its last va_space is destroyed.
#define UVM_GMEMCTL_FORGET_GROUP    _IOWR(UVM_GMEMCTL_MAGIC, 4, UVM_GMEMCTL_FORGET_GROUP_PARAMS)

#endif // __UVM_GMEMCTL_H__
