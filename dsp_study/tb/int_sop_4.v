// int_sop_4.v: side study, simulation only. The arch's sop_4 mode, timed as VPR times it and as VTR's own behavioral
// reference writes it (koios dla_like, dsp_block_16_8_false): the operands are registered, the sum is registered, and
// chainout is the registered sum, so a chain costs one cycle per DSP. VTR uses the arch's primitive; this file never
// goes to VTR. An open chainin reads 0.
module int_sop_4 (
    input  wire               clk,
    input  wire               reset,
    input  wire [11:0]        mode_sigs,
    input  wire signed [8:0]  ax, ay, bx, by, cx, cy, dx, dy,
    input  wire [63:0]        chainin,
    output reg  [63:0]        result,
    output wire [63:0]        chainout
);
    reg signed [8:0] ax_q, ay_q, bx_q, by_q, cx_q, cy_q, dx_q, dy_q;
    wire signed [63:0] ci = (^chainin === 1'bx) ? 64'sd0 : $signed(chainin);
    wire signed [63:0] pa = ax_q * ay_q;
    wire signed [63:0] pb = bx_q * by_q;
    wire signed [63:0] pc = cx_q * cy_q;
    wire signed [63:0] pd = dx_q * dy_q;
    always @(posedge clk) begin
        ax_q <= ax; ay_q <= ay; bx_q <= bx; by_q <= by;
        cx_q <= cx; cy_q <= cy; dx_q <= dx; dy_q <= dy;
        result <= pa + pb + pc + pd + ci;
    end
    assign chainout = result;
endmodule
