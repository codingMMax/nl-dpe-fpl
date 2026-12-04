// int_sop_2.v: full-precision study, simulation only. The arch's sop_2 mode (18x19, sum of 2):
// result = ax ay + bx by + chainin, 37 bits. It is timed as tb/int_sop_4.v: the operands are registered, the sum is
// registered, and chainout is the registered sum, so a chain costs one cycle per DSP. VTR uses the arch's primitive;
// this file never goes to VTR. An open chainin reads 0.
module int_sop_2 (
    input  wire               clk,
    input  wire               reset,
    input  wire [11:0]        mode_sigs,
    input  wire signed [17:0] ax, bx,
    input  wire signed [18:0] ay, by,
    input  wire [36:0]        chainin,
    output reg  [36:0]        result,
    output wire [36:0]        chainout
);
    reg signed [17:0] ax_q, bx_q;
    reg signed [18:0] ay_q, by_q;
    wire signed [36:0] ci = (^chainin === 1'bx) ? 37'sd0 : $signed(chainin);
    wire signed [36:0] pa = ax_q * ay_q;
    wire signed [36:0] pb = bx_q * by_q;
    always @(posedge clk) begin
        ax_q <= ax; ay_q <= ay; bx_q <= bx; by_q <= by;
        result <= pa + pb + ci;
    end
    assign chainout = result;
endmodule
