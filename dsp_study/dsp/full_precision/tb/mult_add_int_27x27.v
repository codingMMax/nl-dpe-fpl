// mult_add_int_27x27.v: full-precision study, simulation only. The arch's 27x27 plus 64 mode:
// result = ax ay + bx + chainin, 64 bits. It is timed as tb/int_sop_4.v: the operands are registered, the sum is
// registered, and chainout is the registered sum. VTR uses the arch's primitive; this file never goes to VTR.
// An open chainin reads 0. The study does not use the scan ports: scanout is the registered ax.
module mult_add_int_27x27 (
    input  wire               clk,
    input  wire               reset,
    input  wire [11:0]        mode_sigs,
    input  wire signed [26:0] ax, ay,
    input  wire signed [35:0] bx,
    input  wire [63:0]        chainin,
    input  wire [26:0]        scanin,
    output reg  [63:0]        result,
    output wire [63:0]        chainout,
    output wire [26:0]        scanout
);
    reg signed [26:0] ax_q, ay_q;
    reg signed [35:0] bx_q;
    wire signed [63:0] ci = (^chainin === 1'bx) ? 64'sd0 : $signed(chainin);
    wire signed [63:0] p  = ax_q * ay_q;
    always @(posedge clk) begin
        ax_q <= ax; ay_q <= ay; bx_q <= bx;
        result <= p + bx_q + ci;
    end
    assign chainout = result;
    assign scanout  = ax_q;
endmodule
