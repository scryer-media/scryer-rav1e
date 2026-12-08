// SPDX-License-Identifier: BSD-2-Clause

// dav1d: checked_call preserves and probes the AAPCS64 d8..d15 and x19..x28.
.macro abi_registers op, base
    \op d8,  d9,  [\base, #0]
    \op d10, d11, [\base, #16]
    \op d12, d13, [\base, #32]
    \op d14, d15, [\base, #48]
    \op x19, x20, [\base, #64]
    \op x21, x22, [\base, #80]
    \op x23, x24, [\base, #96]
    \op x25, x26, [\base, #112]
    \op x27, x28, [\base, #128]
.endm

.text
.p2align 2
.globl {trampoline}
{trampoline}:
    sub sp, sp, #176
    stp x29, x30, [sp, #144]
    // dav1d: checked_call links the saved frame pointer and return address.
    add x29, sp, #144
    str x3, [sp, #160]
    abi_registers stp, sp
    abi_registers ldp, x2
    mov x16, x0
    mov x17, x1
    ldp x0, x1, [x17]
    ldp x2, x3, [x17, #16]
    ldp x4, x5, [x17, #32]
    ldp x6, x7, [x17, #48]
    // The ninth argument goes on the stack, as AAPCS64 passes it.
    ldr x9, [x17, #64]
    sub sp, sp, #16
    str x9, [sp]
    blr x16
    add sp, sp, #16
    ldr x17, [sp, #160]
    abi_registers stp, x17
    abi_registers ldp, sp
    ldp x29, x30, [sp, #144]
    add sp, sp, #176
    ret

.purgem abi_registers
