// SPDX-License-Identifier: BSD-2-Clause

// dav1d: checked_call preserves and probes the System V rbx, rbp and
// r12..r15, and checks that the kernel returns with a clean upper vector state.
// Arguments: rdi = kernel, rsi = eleven argument words, rdx = expected
// values, rcx = observed values, r8 = nonzero when XGETBV reports XINUSE.
// Values: rbx, rbp, r12, r13, r14, r15, four stack canaries, then XINUSE.
// Frame: [0, 40) stack arguments 6..10, [40, 72) canaries above them,
// [72, 80) observed pointer, [80, 88) XINUSE flag. The call is made with
// rsp 16-byte aligned.

.text
.p2align 4
.globl {trampoline}
{trampoline}:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 88
    mov qword ptr [rsp + 72], rcx
    mov qword ptr [rsp + 80], r8
    mov rax, rdi
    mov r10, rsi
    mov r11, qword ptr [r10 + 48]
    mov qword ptr [rsp], r11
    mov r11, qword ptr [r10 + 56]
    mov qword ptr [rsp + 8], r11
    mov r11, qword ptr [r10 + 64]
    mov qword ptr [rsp + 16], r11
    mov r11, qword ptr [r10 + 72]
    mov qword ptr [rsp + 24], r11
    mov r11, qword ptr [r10 + 80]
    mov qword ptr [rsp + 32], r11
    mov r11, qword ptr [rdx + 48]
    mov qword ptr [rsp + 40], r11
    mov r11, qword ptr [rdx + 56]
    mov qword ptr [rsp + 48], r11
    mov r11, qword ptr [rdx + 64]
    mov qword ptr [rsp + 56], r11
    mov r11, qword ptr [rdx + 72]
    mov qword ptr [rsp + 64], r11
    mov rbx, qword ptr [rdx]
    mov rbp, qword ptr [rdx + 8]
    mov r12, qword ptr [rdx + 16]
    mov r13, qword ptr [rdx + 24]
    mov r14, qword ptr [rdx + 32]
    mov r15, qword ptr [rdx + 40]
    mov rdi, qword ptr [r10]
    mov rsi, qword ptr [r10 + 8]
    mov rdx, qword ptr [r10 + 16]
    mov rcx, qword ptr [r10 + 24]
    mov r8, qword ptr [r10 + 32]
    mov r9, qword ptr [r10 + 40]
    cmp qword ptr [rsp + 80], 0
    je 2f
    vzeroupper
2:
    call rax
    xor eax, eax
    cmp qword ptr [rsp + 80], 0
    je 3f
    mov ecx, 1
    xgetbv
3:
    mov r10, qword ptr [rsp + 72]
    mov qword ptr [r10 + 80], rax
    mov qword ptr [r10], rbx
    mov qword ptr [r10 + 8], rbp
    mov qword ptr [r10 + 16], r12
    mov qword ptr [r10 + 24], r13
    mov qword ptr [r10 + 32], r14
    mov qword ptr [r10 + 40], r15
    mov r11, qword ptr [rsp + 40]
    mov qword ptr [r10 + 48], r11
    mov r11, qword ptr [rsp + 48]
    mov qword ptr [r10 + 56], r11
    mov r11, qword ptr [rsp + 56]
    mov qword ptr [r10 + 64], r11
    mov r11, qword ptr [rsp + 64]
    mov qword ptr [r10 + 72], r11
    add rsp, 88
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
