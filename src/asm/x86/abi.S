// SPDX-License-Identifier: BSD-2-Clause

// dav1d: checked_call preserves and probes the Win64 xmm6..xmm15 and
// rbx, rbp, rdi, rsi, r12..r15.
// Arguments: rcx = kernel, rdx = eleven argument words, r8 = expected values,
// r9 = observed values. Both value arrays hold xmm6..xmm15 (two words
// each) followed by rbx, rbp, rdi, rsi, r12, r13, r14, r15.
// Frame: [0, 32) shadow space, [32, 88) stack arguments 4..10, [88, 96)
// padding, [96, 256) caller xmm6..xmm15, [256, 264) observed pointer.

.text
.p2align 4
.globl {trampoline}
{trampoline}:
    push rbp
    push rbx
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 264
    movdqu xmmword ptr [rsp + 96], xmm6
    movdqu xmmword ptr [rsp + 112], xmm7
    movdqu xmmword ptr [rsp + 128], xmm8
    movdqu xmmword ptr [rsp + 144], xmm9
    movdqu xmmword ptr [rsp + 160], xmm10
    movdqu xmmword ptr [rsp + 176], xmm11
    movdqu xmmword ptr [rsp + 192], xmm12
    movdqu xmmword ptr [rsp + 208], xmm13
    movdqu xmmword ptr [rsp + 224], xmm14
    movdqu xmmword ptr [rsp + 240], xmm15
    mov qword ptr [rsp + 256], r9
    mov rax, rcx
    mov r10, rdx
    mov r11, qword ptr [r10 + 32]
    mov qword ptr [rsp + 32], r11
    mov r11, qword ptr [r10 + 40]
    mov qword ptr [rsp + 40], r11
    mov r11, qword ptr [r10 + 48]
    mov qword ptr [rsp + 48], r11
    mov r11, qword ptr [r10 + 56]
    mov qword ptr [rsp + 56], r11
    mov r11, qword ptr [r10 + 64]
    mov qword ptr [rsp + 64], r11
    mov r11, qword ptr [r10 + 72]
    mov qword ptr [rsp + 72], r11
    mov r11, qword ptr [r10 + 80]
    mov qword ptr [rsp + 80], r11
    movdqu xmm6, xmmword ptr [r8]
    movdqu xmm7, xmmword ptr [r8 + 16]
    movdqu xmm8, xmmword ptr [r8 + 32]
    movdqu xmm9, xmmword ptr [r8 + 48]
    movdqu xmm10, xmmword ptr [r8 + 64]
    movdqu xmm11, xmmword ptr [r8 + 80]
    movdqu xmm12, xmmword ptr [r8 + 96]
    movdqu xmm13, xmmword ptr [r8 + 112]
    movdqu xmm14, xmmword ptr [r8 + 128]
    movdqu xmm15, xmmword ptr [r8 + 144]
    mov rbx, qword ptr [r8 + 160]
    mov rbp, qword ptr [r8 + 168]
    mov rdi, qword ptr [r8 + 176]
    mov rsi, qword ptr [r8 + 184]
    mov r12, qword ptr [r8 + 192]
    mov r13, qword ptr [r8 + 200]
    mov r14, qword ptr [r8 + 208]
    mov r15, qword ptr [r8 + 216]
    mov rcx, qword ptr [r10]
    mov rdx, qword ptr [r10 + 8]
    mov r9, qword ptr [r10 + 24]
    mov r8, qword ptr [r10 + 16]
    call rax
    mov rax, qword ptr [rsp + 256]
    movdqu xmmword ptr [rax], xmm6
    movdqu xmmword ptr [rax + 16], xmm7
    movdqu xmmword ptr [rax + 32], xmm8
    movdqu xmmword ptr [rax + 48], xmm9
    movdqu xmmword ptr [rax + 64], xmm10
    movdqu xmmword ptr [rax + 80], xmm11
    movdqu xmmword ptr [rax + 96], xmm12
    movdqu xmmword ptr [rax + 112], xmm13
    movdqu xmmword ptr [rax + 128], xmm14
    movdqu xmmword ptr [rax + 144], xmm15
    mov qword ptr [rax + 160], rbx
    mov qword ptr [rax + 168], rbp
    mov qword ptr [rax + 176], rdi
    mov qword ptr [rax + 184], rsi
    mov qword ptr [rax + 192], r12
    mov qword ptr [rax + 200], r13
    mov qword ptr [rax + 208], r14
    mov qword ptr [rax + 216], r15
    movdqu xmm6, xmmword ptr [rsp + 96]
    movdqu xmm7, xmmword ptr [rsp + 112]
    movdqu xmm8, xmmword ptr [rsp + 128]
    movdqu xmm9, xmmword ptr [rsp + 144]
    movdqu xmm10, xmmword ptr [rsp + 160]
    movdqu xmm11, xmmword ptr [rsp + 176]
    movdqu xmm12, xmmword ptr [rsp + 192]
    movdqu xmm13, xmmword ptr [rsp + 208]
    movdqu xmm14, xmmword ptr [rsp + 224]
    movdqu xmm15, xmmword ptr [rsp + 240]
    add rsp, 264
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbx
    pop rbp
    ret
