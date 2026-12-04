// softmax.v of dsp_study/dsp/full_precision/ and dsp_study/hybrid/full_precision/ — the softmax kernel on DSPs, with
// its accumulator, full precision (PLAN.md, exp.md D40 and D39). The two files are identical.
// It is a copy of dsp/softmax.v: the same stages, slots and phases, with the integer softmax of precision_bounds.py.
// Function: the softmax over the scores, block by block, and the sum of P V. Each product is on a DSP.
//   u = d c is the distance of a score below the maximum of its row, in log2 units with 12 fraction bits.
//   P = 2^-u has 17 bits. l = sum of P is exact. o has 27 bits: each o_part is rounded before the add.
//   The carry multiplies l and o by alpha = 2^-(the rise of the maximum). O = o x the reciprocal of l.
// Top module: dsp_softmax. Other module: nl_table, the table of the exp unit. ref.py writes it. Do not edit it.
// DSPs: Q + 1 for u, TO for o, 1 for l, each a mult_add_int_27x27.
// Test: run.py sim softmax. Simulate with tb/mult_add_int_27x27.v of this folder.

// nl_table: The table of the exp unit: 256 entries of 2^(-i/256), each with the step to the next entry. ref.py
//   writes it (nl_table_text). Do not edit it.
module nl_table #(
    parameter MODE = 2                      // 2 EXP: the table of 2^(-i/256). It is the only mode
) (
    input  wire [7:0]  x,                   // i: the top 8 fraction bits of the exp input u
    output wire [26:0] y                    // {t[i] - t[i+1] (9 bits), t[i] (18 bits)}, t[i] = round(2^17 2^(-i/256))
);
    function [26:0] exp27;
        input [7:0] v;
        case (v)
            8'h00: exp27 = 27'h58a0000;  8'h01: exp27 = 27'h589fe9e;  8'h02: exp27 = 27'h581fd3c;  8'h03: exp27 = 27'h581fbdc;
            8'h04: exp27 = 27'h579fa7c;  8'h05: exp27 = 27'h579f91e;  8'h06: exp27 = 27'h575f7c0;  8'h07: exp27 = 27'h571f663;
            8'h08: exp27 = 27'h569f507;  8'h09: exp27 = 27'h569f3ad;  8'h0a: exp27 = 27'h565f253;  8'h0b: exp27 = 27'h561f0fa;
            8'h0c: exp27 = 27'h55defa2;  8'h0d: exp27 = 27'h559ee4b;  8'h0e: exp27 = 27'h559ecf5;  8'h0f: exp27 = 27'h551eb9f;
            8'h10: exp27 = 27'h54dea4b;  8'h11: exp27 = 27'h54de8f8;  8'h12: exp27 = 27'h545e7a5;  8'h13: exp27 = 27'h545e654;
            8'h14: exp27 = 27'h541e503;  8'h15: exp27 = 27'h53de3b3;  8'h16: exp27 = 27'h539e264;  8'h17: exp27 = 27'h535e116;
            8'h18: exp27 = 27'h531dfc9;  8'h19: exp27 = 27'h52dde7d;  8'h1a: exp27 = 27'h529dd32;  8'h1b: exp27 = 27'h529dbe8;
            8'h1c: exp27 = 27'h521da9e;  8'h1d: exp27 = 27'h521d956;  8'h1e: exp27 = 27'h51dd80e;  8'h1f: exp27 = 27'h515d6c7;
            8'h20: exp27 = 27'h515d582;  8'h21: exp27 = 27'h515d43d;  8'h22: exp27 = 27'h50dd2f8;  8'h23: exp27 = 27'h509d1b5;
            8'h24: exp27 = 27'h509d073;  8'h25: exp27 = 27'h501cf31;  8'h26: exp27 = 27'h501cdf1;  8'h27: exp27 = 27'h4fdccb1;
            8'h28: exp27 = 27'h4f9cb72;  8'h29: exp27 = 27'h4f5ca34;  8'h2a: exp27 = 27'h4f1c8f7;  8'h2b: exp27 = 27'h4f1c7bb;
            8'h2c: exp27 = 27'h4edc67f;  8'h2d: exp27 = 27'h4e5c544;  8'h2e: exp27 = 27'h4e5c40b;  8'h2f: exp27 = 27'h4e1c2d2;
            8'h30: exp27 = 27'h4ddc19a;  8'h31: exp27 = 27'h4ddc063;  8'h32: exp27 = 27'h4d5bf2c;  8'h33: exp27 = 27'h4d5bdf7;
            8'h34: exp27 = 27'h4d1bcc2;  8'h35: exp27 = 27'h4cdbb8e;  8'h36: exp27 = 27'h4c9ba5b;  8'h37: exp27 = 27'h4c9b929;
            8'h38: exp27 = 27'h4c1b7f7;  8'h39: exp27 = 27'h4c1b6c7;  8'h3a: exp27 = 27'h4bdb597;  8'h3b: exp27 = 27'h4b9b468;
            8'h3c: exp27 = 27'h4b5b33a;  8'h3d: exp27 = 27'h4b5b20d;  8'h3e: exp27 = 27'h4adb0e0;  8'h3f: exp27 = 27'h4adafb5;
            8'h40: exp27 = 27'h4a9ae8a;  8'h41: exp27 = 27'h4a5ad60;  8'h42: exp27 = 27'h4a5ac37;  8'h43: exp27 = 27'h49dab0e;
            8'h44: exp27 = 27'h49da9e7;  8'h45: exp27 = 27'h499a8c0;  8'h46: exp27 = 27'h495a79a;  8'h47: exp27 = 27'h495a675;
            8'h48: exp27 = 27'h48da550;  8'h49: exp27 = 27'h48da42d;  8'h4a: exp27 = 27'h489a30a;  8'h4b: exp27 = 27'h489a1e8;
            8'h4c: exp27 = 27'h481a0c6;  8'h4d: exp27 = 27'h4819fa6;  8'h4e: exp27 = 27'h47d9e86;  8'h4f: exp27 = 27'h4799d67;
            8'h50: exp27 = 27'h4759c49;  8'h51: exp27 = 27'h4759b2c;  8'h52: exp27 = 27'h4719a0f;  8'h53: exp27 = 27'h46d98f3;
            8'h54: exp27 = 27'h46997d8;  8'h55: exp27 = 27'h46996be;  8'h56: exp27 = 27'h46195a4;  8'h57: exp27 = 27'h465948c;
            8'h58: exp27 = 27'h45d9373;  8'h59: exp27 = 27'h459925c;  8'h5a: exp27 = 27'h4599146;  8'h5b: exp27 = 27'h4559030;
            8'h5c: exp27 = 27'h4518f1b;  8'h5d: exp27 = 27'h4518e07;  8'h5e: exp27 = 27'h44d8cf3;  8'h5f: exp27 = 27'h4498be0;
            8'h60: exp27 = 27'h4458ace;  8'h61: exp27 = 27'h44589bd;  8'h62: exp27 = 27'h43d88ac;  8'h63: exp27 = 27'h43d879d;
            8'h64: exp27 = 27'h43d868e;  8'h65: exp27 = 27'h435857f;  8'h66: exp27 = 27'h4358472;  8'h67: exp27 = 27'h4318365;
            8'h68: exp27 = 27'h4318259;  8'h69: exp27 = 27'h42d814d;  8'h6a: exp27 = 27'h4298042;  8'h6b: exp27 = 27'h4257f38;
            8'h6c: exp27 = 27'h4217e2f;  8'h6d: exp27 = 27'h4217d27;  8'h6e: exp27 = 27'h41d7c1f;  8'h6f: exp27 = 27'h41d7b18;
            8'h70: exp27 = 27'h4157a11;  8'h71: exp27 = 27'h415790c;  8'h72: exp27 = 27'h4157807;  8'h73: exp27 = 27'h40d7702;
            8'h74: exp27 = 27'h40d75ff;  8'h75: exp27 = 27'h40974fc;  8'h76: exp27 = 27'h40973fa;  8'h77: exp27 = 27'h40572f8;
            8'h78: exp27 = 27'h40171f7;  8'h79: exp27 = 27'h3fd70f7;  8'h7a: exp27 = 27'h3fd6ff8;  8'h7b: exp27 = 27'h3f96ef9;
            8'h7c: exp27 = 27'h3f56dfb;  8'h7d: exp27 = 27'h3f56cfe;  8'h7e: exp27 = 27'h3f16c01;  8'h7f: exp27 = 27'h3ed6b05;
            8'h80: exp27 = 27'h3ed6a0a;  8'h81: exp27 = 27'h3e9690f;  8'h82: exp27 = 27'h3e56815;  8'h83: exp27 = 27'h3e1671c;
            8'h84: exp27 = 27'h3e16624;  8'h85: exp27 = 27'h3e1652c;  8'h86: exp27 = 27'h3d96434;  8'h87: exp27 = 27'h3d9633e;
            8'h88: exp27 = 27'h3d56248;  8'h89: exp27 = 27'h3d56153;  8'h8a: exp27 = 27'h3d1605e;  8'h8b: exp27 = 27'h3cd5f6a;
            8'h8c: exp27 = 27'h3cd5e77;  8'h8d: exp27 = 27'h3c95d84;  8'h8e: exp27 = 27'h3c55c92;  8'h8f: exp27 = 27'h3c55ba1;
            8'h90: exp27 = 27'h3bd5ab0;  8'h91: exp27 = 27'h3c159c1;  8'h92: exp27 = 27'h3bd58d1;  8'h93: exp27 = 27'h3b957e2;
            8'h94: exp27 = 27'h3b556f4;  8'h95: exp27 = 27'h3b55607;  8'h96: exp27 = 27'h3b1551a;  8'h97: exp27 = 27'h3ad542e;
            8'h98: exp27 = 27'h3ad5343;  8'h99: exp27 = 27'h3a95258;  8'h9a: exp27 = 27'h3a9516e;  8'h9b: exp27 = 27'h3a55084;
            8'h9c: exp27 = 27'h3a14f9b;  8'h9d: exp27 = 27'h3a14eb3;  8'h9e: exp27 = 27'h39d4dcb;  8'h9f: exp27 = 27'h3994ce4;
            8'ha0: exp27 = 27'h3994bfe;  8'ha1: exp27 = 27'h3954b18;  8'ha2: exp27 = 27'h3954a33;  8'ha3: exp27 = 27'h391494e;
            8'ha4: exp27 = 27'h38d486a;  8'ha5: exp27 = 27'h38d4787;  8'ha6: exp27 = 27'h38946a4;  8'ha7: exp27 = 27'h38545c2;
            8'ha8: exp27 = 27'h38544e1;  8'ha9: exp27 = 27'h3854400;  8'haa: exp27 = 27'h37d431f;  8'hab: exp27 = 27'h37d4240;
            8'hac: exp27 = 27'h37d4161;  8'had: exp27 = 27'h3794082;  8'hae: exp27 = 27'h3753fa4;  8'haf: exp27 = 27'h3753ec7;
            8'hb0: exp27 = 27'h3713dea;  8'hb1: exp27 = 27'h36d3d0e;  8'hb2: exp27 = 27'h36d3c33;  8'hb3: exp27 = 27'h3693b58;
            8'hb4: exp27 = 27'h3693a7e;  8'hb5: exp27 = 27'h36539a4;  8'hb6: exp27 = 27'h36538cb;  8'hb7: exp27 = 27'h36137f2;
            8'hb8: exp27 = 27'h35d371a;  8'hb9: exp27 = 27'h35d3643;  8'hba: exp27 = 27'h359356c;  8'hbb: exp27 = 27'h3553496;
            8'hbc: exp27 = 27'h35533c1;  8'hbd: exp27 = 27'h35532ec;  8'hbe: exp27 = 27'h3513217;  8'hbf: exp27 = 27'h34d3143;
            8'hc0: exp27 = 27'h34d3070;  8'hc1: exp27 = 27'h3492f9d;  8'hc2: exp27 = 27'h3492ecb;  8'hc3: exp27 = 27'h3452df9;
            8'hc4: exp27 = 27'h3412d28;  8'hc5: exp27 = 27'h3412c58;  8'hc6: exp27 = 27'h33d2b88;  8'hc7: exp27 = 27'h33d2ab9;
            8'hc8: exp27 = 27'h33929ea;  8'hc9: exp27 = 27'h339291c;  8'hca: exp27 = 27'h335284e;  8'hcb: exp27 = 27'h3352781;
            8'hcc: exp27 = 27'h33126b4;  8'hcd: exp27 = 27'h32d25e8;  8'hce: exp27 = 27'h32d251d;  8'hcf: exp27 = 27'h3292452;
            8'hd0: exp27 = 27'h3292388;  8'hd1: exp27 = 27'h32522be;  8'hd2: exp27 = 27'h32521f5;  8'hd3: exp27 = 27'h321212c;
            8'hd4: exp27 = 27'h3212064;  8'hd5: exp27 = 27'h31d1f9c;  8'hd6: exp27 = 27'h31d1ed5;  8'hd7: exp27 = 27'h3191e0e;
            8'hd8: exp27 = 27'h3151d48;  8'hd9: exp27 = 27'h3151c83;  8'hda: exp27 = 27'h3111bbe;  8'hdb: exp27 = 27'h3111afa;
            8'hdc: exp27 = 27'h3111a36;  8'hdd: exp27 = 27'h3091972;  8'hde: exp27 = 27'h30d18b0;  8'hdf: exp27 = 27'h30517ed;
            8'he0: exp27 = 27'h309172c;  8'he1: exp27 = 27'h301166a;  8'he2: exp27 = 27'h30515aa;  8'he3: exp27 = 27'h2fd14e9;
            8'he4: exp27 = 27'h2fd142a;  8'he5: exp27 = 27'h2fd136b;  8'he6: exp27 = 27'h2f912ac;  8'he7: exp27 = 27'h2f911ee;
            8'he8: exp27 = 27'h2f51130;  8'he9: exp27 = 27'h2f51073;  8'hea: exp27 = 27'h2f10fb6;  8'heb: exp27 = 27'h2ed0efa;
            8'hec: exp27 = 27'h2ed0e3f;  8'hed: exp27 = 27'h2ed0d84;  8'hee: exp27 = 27'h2e90cc9;  8'hef: exp27 = 27'h2e50c0f;
            8'hf0: exp27 = 27'h2e90b56;  8'hf1: exp27 = 27'h2e10a9c;  8'hf2: exp27 = 27'h2e109e4;  8'hf3: exp27 = 27'h2e1092c;
            8'hf4: exp27 = 27'h2dd0874;  8'hf5: exp27 = 27'h2d907bd;  8'hf6: exp27 = 27'h2d90707;  8'hf7: exp27 = 27'h2d90651;
            8'hf8: exp27 = 27'h2d5059b;  8'hf9: exp27 = 27'h2d504e6;  8'hfa: exp27 = 27'h2d10431;  8'hfb: exp27 = 27'h2cd037d;
            8'hfc: exp27 = 27'h2cd02ca;  8'hfd: exp27 = 27'h2cd0217;  8'hfe: exp27 = 27'h2c90164;  8'hff: exp27 = 27'h2c900b2;
            default: exp27 = 27'h0000000;
        endcase
    endfunction

    generate
        if (MODE == 2) begin : g_exp
            assign y = exp27(x);
        end else begin : g_bad_param
            nl_table_mode_outside_domain u_bad ();
        end
    endgenerate
endmodule

// dsp_softmax: The online softmax with its accumulator, on DSPs. The exp unit is a table in CLBs with one linear step.
module dsp_softmax #(                               // one parameter on each line: the top generator reads this header
    parameter S = 64,                               // the tile spec: query rows (S <= I)
    parameter BKV = 16,                             //   keys in one block
    parameter N = 128,                              //   keys
    parameter D = 64,                               //   row width
    parameter C = 64,                               // the crossbar columns of the tiling: a window is I = C elements
    parameter OW = 29,                              // o_part bits: the exact sum of P V over one block
    parameter LN = 7,                               // log2 N
    parameter SO = 5,                               // the rounding shift of an o_part before the accumulator: LN - 2
    parameter FS = 28,                              // the final scale: the right shift of o x the reciprocal of l
    parameter SB = 22,                              // bits of one score
    parameter OB = 8,                               // bits of one O value
    parameter CSH = 1,                              // the exp scale u = d c: the rounding right shift of d before c,
    parameter CC = 36933,                           //   the mantissa c of 16 bits,
    parameter CE = 17,                              //   and the right shift of d c
    parameter PB = 17,                              // bits of one P value: do not set it
    parameter Q = C / 8,                            // scores in one cycle
    parameter TO = D * Q / BKV                      // accumulator lanes: S * D elements in T cycles
) (
    input  wire              clk,
    input  wire              reset,
    input  wire              start,
    output wire              s_rd,                  // s_d is taken this cycle
    input  wire [Q*SB-1:0]   s_d,
    output reg               p_v,
    output reg  [Q*PB-1:0]   p_d,
    output wire              op_rd,                 // op_d is taken this cycle
    input  wire [TO*OW-1:0]  op_d,
    output reg               y_v,
    output reg  [TO*OB-1:0]  y_d,
    output reg               done
);
    localparam I   = C;
    localparam B   = N / BKV;                       // blocks
    localparam WPR = BKV / Q;                       // words in one row, in A and B; also in E, D / TO
    localparam T   = S * WPR;                       // cycles in one slot
    localparam LT  = $clog2(T), LW = $clog2(WPR), LR = $clog2(S), LB = $clog2(B + 3);
    localparam KE  = 12;                            // fraction bits of the exp input u
    localparam VB  = 8;                             // bits of one V value
    localparam OS  = 27;                            // o bits: one port of the 27x27 DSP mode
    localparam UW  = 34 - CE;                       // bits of u = (d c) >> CE: d is cut to 18 bits and c has 16
    localparam ZW  = UW - KE;                       // integer bits of u
    localparam WS  = PB + $clog2(Q);                // a word's sum of P
    localparam SPW = PB + $clog2(BKV);              // a row's sum of P
    localparam LWD = PB + LN;                       // l bits: the exact sum of P
    localparam HW  = (LWD > 26) ? LWD - 26 : 1;     // bits of l above the 26 bits that the DSP port takes
    localparam LCA = (OB + 2 < 25 - LN) ? OB + 2 : 25 - LN;
    localparam LCB = (LCA < PB) ? LCA : PB;         // bits of l in the reciprocal: min(OB + 2, 25 - LN, PB)
    localparam DW  = LCB + 1;                       // bits of the reciprocal, and of a remainder of its divider
    localparam RW  = DW + LN;                       // bits of the reciprocal with the shift of its row
    localparam XW  = (RW > PB + 1) ? RW : PB + 1;   // bits of one row factor: alpha, or the reciprocal
    localparam KW  = $clog2(LN + 1);                // bits of the shift of a row
    localparam CL  = 6;                             // cycles from the end of a row in A to its alpha in xa
    localparam RL  = LCB + 3;                       // cycles from l of a row to its reciprocal in xa
    localparam LF  = $clog2(S + RL + 2);
    localparam LWX = (LW > 0) ? LW : 1;             // bits of the word index in a row (WPR = 1: the row has no index)
    localparam [26:0] CCW  = CC;                    // c on a DSP port
    localparam [35:0] RNDU = 36'd1 << (CE - 1);     // the rounding of u
    localparam [35:0] RNDE = 36'd1 << (PB - 1);     // the rounding of the carry
    localparam [35:0] RNDF = 36'd1 << (FS - 1);     // the rounding of the final scale
    localparam [SB:0] HALF = (CSH > 0) ? ({{SB{1'b0}}, 1'b1} << (CSH - 1)) : {(SB+1){1'b0}};   // the rounding of the cut of d

    // Guard: S and WPR are powers of two, 8 <= S <= I, and BKV and N are whole multiples.
    // The widths: the DSP ports hold d, c, o, alpha and the reciprocal, and SO and FS have the values of the design.
    generate
        if ((S & (S - 1)) != 0 || S < 8 || S > I || BKV % Q != 0 || (WPR & (WPR - 1)) != 0 || (D * Q) % BKV != 0
            || TO < 1 || N % BKV != 0 || (1 << LN) != N
            || PB != 17 || SB < 18 || SB > 40 || CSH < 0 || CSH >= SB || CC < 1 || CC >= (1 << 16) || CE < 1 || ZW < 1 || ZW > 8
            || OW < PB + VB + $clog2(BKV) || OW - SO > OS || SO != ((PB + VB + LN > OS) ? PB + VB + LN - OS : 0)
            || LCB < 2 || RW > 26 || OB < 2 || FS != LCB - 1 - (OB - VB) - SO + PB + LN || FS < 1 || FS + OB > 52
            || LWD > 30 || T < CL + 3)
        begin : g_bad_param
            dsp_softmax_parameters_outside_domain u_bad ();
        end
    endgenerate

    function [SB-1:0] ofs;                          // a score as offset binary: signed order as unsigned order
        input [SB-1:0] v;
        ofs = {~v[SB-1], v[SB-2:0]};
    endfunction

    function [17:0] cut;                            // a distance d, rounded to its top bits and saturated to 18 bits
        input [SB-1:0] d;
        reg [SB:0] h;
        begin
            h = ({1'b0, d} + HALF) >> CSH;
            cut = (|(h >> 18)) ? 18'h3ffff : h[17:0];
        end
    endfunction

    function [KE:0] step;                           // the table step x the low bits of u, in CLBs: one add for each bit
        input [8:0] slope;
        input [KE-9:0] r;
        integer i;
        begin
            step = {(KE+1){1'b0}};
            for (i = 0; i < KE - 8; i = i + 1) if (r[i]) step = step + ({{(KE-8){1'b0}}, slope} << i);
        end
    endfunction

    function [OB-1:0] sato;                         // o x the reciprocal, shifted by FS and saturated to OB bits
        input [52:0] v;
        reg signed [52:0] w;
        begin
            w = $signed(v) >>> FS;
            sato = (!w[52] && |w[51:OB-1]) ? {1'b0, {(OB-1){1'b1}}} : (w[52] && !(&w[51:OB-1])) ? {1'b1, {(OB-1){1'b0}}}
                   : w[OB-1:0];
        end
    endfunction

    function [KW-1:0] lead;                         // the bits of l above PB: 0 to LN
        input [LWD-1:0] v;
        integer i;
        begin
            lead = {KW{1'b0}};
            for (i = 1; i <= LN; i = i + 1) if (v[PB-1+i]) lead = i;
        end
    endfunction

    function [HW+PB:0] hmul;                        // the high bits of l x alpha, in CLBs: one add for each bit
        input [HW-1:0] h;
        input [PB:0] a;
        integer i;
        begin
            hmul = {(HW+PB+1){1'b0}};
            for (i = 0; i < HW; i = i + 1) if (h[i]) hmul = hmul + ({{HW{1'b0}}, a} << i);
        end
    endfunction

    function first_w;                               // word x of a slot is the first word of its row
        input [LT-1:0] x;
        first_w = (WPR == 1) || (x[LWX-1:0] == 0);
    endfunction

    function last_w;                                // word x of a slot is the last word of its row
        input [LT-1:0] x;
        last_w = (WPR == 1) || (x[LWX-1:0] == WPR - 1);
    endfunction

    // The slots.
    reg          running;
    reg          rpar;                              // the block B reads: ~sl[0], kept in a register
    reg [LB-1:0] sl;
    reg [LT-1:0] t;
    reg [2:0]    ph;                                // 0 idle, 1 l -> the reciprocal -> xa, 2 and 3 xa -> cb, 4 cb -> al,
    reg [LF-1:0] f;                                 // 5 final, 6 flush
    wire         a_on  = running && sl < B;
    wire         b_on  = running && sl >= 1 && sl <= B;
    wire         e_on  = running && sl >= 2;
    wire         f_on  = ph == 5;
    wire         t_end = t == T - 1;
    wire         done_e, done_l;
    assign s_rd = a_on;

    always @(posedge clk) begin
        done <= 1'b0;
        if (reset) begin
            running <= 0; sl <= 0; t <= 0; ph <= 0; f <= 0; rpar <= 1;
        end else begin
            if (running || f_on) t <= t + 1'b1;
            if (start && !running && ph == 0) begin running <= 1; sl <= 0; t <= 0; rpar <= 1; end
            if (running && t_end) begin
                sl <= sl + 1'b1;
                rpar <= ~rpar;
                if (sl == B + 1) begin running <= 0; ph <= 1; f <= 0; end
            end
            case (ph)
                1: begin f <= f + 1'b1; if (f == S + RL) ph <= 2; end
                2: ph <= 3;
                3: if (done_l) ph <= 4;
                4: if (done_e) ph <= 5;
                5: if (t_end) begin ph <= 6; f <= 0; end
                6: begin f <= f + 1'b1; if (f == 5) begin ph <= 0; done <= 1'b1; end end
                default: ;
            endcase
        end
    end

    // Stage A: the maximum of each row. It also stores the block.
    reg [Q*SB-1:0] s_mem [0:2*T-1];
    reg [SB-1:0]   m_tab [0:S-1];
    reg [SB-1:0]   mn_mem [0:2*S-1];
    reg [Q*SB-1:0] s_q;
    reg            a1, a2, fw1, lw1, lw2, fb1, fb2, par1, par2;
    reg [LR-1:0]   row1, row2;
    reg [SB-1:0]   m_q, m_old;
    wire [LR-1:0]  a_row = t[LT-1:LW];
    always @(posedge clk) begin
        if (a_on) s_mem[{sl[0], t}] <= s_d;
        m_q <= m_tab[a_row];
        m_old <= m_q;
        s_q <= s_d;
        a1 <= !reset && a_on;   a2 <= !reset && a1;
        fw1 <= first_w(t);      lw1 <= last_w(t);           lw2 <= lw1;
        fb1 <= sl == 0;         fb2 <= fb1;
        par1 <= sl[0];          par2 <= par1;
        row1 <= a_row;          row2 <= row1;
    end
    // The maximum of a word: a tree in one flat vector. Node g is at value g.
    wire [2*Q*SB-1:0] mx;
    genvar g;
    assign mx[SB-1:0] = {SB{1'b0}};
    generate
        for (g = 0; g < Q; g = g + 1) begin : leaf
            assign mx[(Q+g)*SB +: SB] = s_q[g*SB +: SB];
        end
        for (g = 1; g < Q; g = g + 1) begin : node
            wire [SB-1:0] lo = mx[(2*g)*SB +: SB];
            wire [SB-1:0] hi = mx[(2*g+1)*SB +: SB];
            assign mx[g*SB +: SB] = (ofs(lo) > ofs(hi)) ? lo : hi;
        end
    endgenerate
    wire [SB-1:0] wmax = mx[2*SB-1:SB];
    reg  [SB-1:0] rmax;
    always @(posedge clk) if (a1) rmax <= (fw1 || ofs(wmax) > ofs(rmax)) ? wmax : rmax;

    wire [SB-1:0] m_new = (fb2 || ofs(rmax) > ofs(m_old)) ? rmax : m_old;
    wire [SB-1:0] dm    = fb2 ? {SB{1'b0}} : m_new - m_old;          // the rise of the maximum of the row: 0 or more
    wire          row_done = a2 && lw2;
    always @(posedge clk) if (row_done) begin
        m_tab[row2] <= m_new;
        mn_mem[{par2, row2}] <= m_new;
    end
    reg [SB-1:0] dm_q;                              // the rise, into the exp lane of the carry
    reg [CL-1:0] rdp;                               // row_done, 1 to CL cycles late
    always @(posedge clk) begin
        dm_q <= dm;
        rdp  <= reset ? {CL{1'b0}} : {rdp[CL-2:0], row_done};
    end

    // Stage B: d = m_new - s, the distance of each score below the maximum of its row: 0 or more.
    reg  [Q*SB-1:0] s_r, x_q;
    reg  [SB-1:0]   mn_r;
    reg  [6:0]      bp;                             // b_on, 1 to 7 cycles late
    wire [LR-1:0]   b_row = t[LT-1:LW];
    always @(posedge clk) begin
        s_r  <= s_mem[{rpar, t}];
        mn_r <= mn_mem[{rpar, b_row}];
        bp   <= reset ? 7'd0 : {bp[5:0], b_on};
    end
    generate
        for (g = 0; g < Q; g = g + 1) begin : sub
            always @(posedge clk) x_q[g*SB +: SB] <= mn_r - s_r[g*SB +: SB];
        end
    endgenerate

    // The exp lanes: 2^-u of a distance d in 5 cycles. Lanes 0 to Q - 1 give P of the x words. Lane Q gives alpha of
    // the rise of a row. A lane is: the cut of d and u = d c on a DSP (2 cycles), the table, the linear step, and the
    // shift by the integer part of u with a rounding. 2^-u is 0 when the cut d is at its top.
    wire [(Q+1)*SB-1:0]     dd = {dm_q, x_q};
    wire [(Q+1)*(PB+1)-1:0] ex;
    generate
        for (g = 0; g <= Q; g = g + 1) begin : eu
            wire [17:0] dc = cut(dd[g*SB +: SB]);
            wire [63:0] ur;
            mult_add_int_27x27 u_m (.clk(clk), .reset(reset), .mode_sigs(12'd0),
                .ax({9'd0, dc}), .ay(CCW), .bx(RNDU), .result(ur), .chainout(), .scanout());
            wire [UW-1:0] uu = ur[CE +: UW];
            wire [26:0]   tq;
            nl_table #(.MODE(2)) u_t (.x(uu[KE-1:KE-8]), .y(tq));
            reg           sat1, sat2, s1, s2;
            reg  [26:0]   t1;
            reg  [KE-9:0] r1;
            reg  [ZW-1:0] z1, z2;
            reg  [17:0]   v2;
            wire [KE:0]   st = step(t1[26:18], r1);
            wire [18:0]   ys = {v2, 1'b0} >> z2;                     // 2 val >> z; then (ys + 1) >> 1 rounds
            wire [18:0]   yr = ys + 19'd1;
            reg  [PB:0]   eq;
            always @(posedge clk) begin
                sat1 <= &dc;        sat2 <= sat1;
                t1 <= tq;           r1 <= uu[KE-9:0];       z1 <= uu[UW-1:KE];      s1 <= sat2;
                v2 <= t1[17:0] - {9'd0, st[KE:KE-8]};           z2 <= z1;       s2 <= s1;
            end
            if (g < Q) begin : p                                     // P: the largest code is 2^PB - 1
                always @(posedge clk) eq <= s2 ? {(PB+1){1'b0}} : yr[18] ? {1'b0, {PB{1'b1}}} : yr[PB+1:1];
            end else begin : a                                       // alpha: 1.0 is 2^PB
                always @(posedge clk) eq <= s2 ? {(PB+1){1'b0}} : yr[PB+1:1];
            end
            assign ex[g*(PB+1) +: PB+1] = eq;
        end
    endgenerate

    // The P words.
    wire            p_now = bp[6];                  // pw holds a P word this cycle
    wire [Q*PB-1:0] pw;
    generate
        for (g = 0; g < Q; g = g + 1) begin : pl
            assign pw[g*PB +: PB] = ex[g*(PB+1) +: PB];
        end
    endgenerate

    // The P output and the sum of each row.
    wire [2*Q*WS-1:0] sm;                           // the word's sum, the same flat tree
    assign sm[WS-1:0] = {WS{1'b0}};
    generate
        for (g = 0; g < Q; g = g + 1) begin : sleaf
            assign sm[(Q+g)*WS +: WS] = pw[g*PB +: PB];
        end
        for (g = 1; g < Q; g = g + 1) begin : snode
            assign sm[g*WS +: WS] = sm[(2*g)*WS +: WS] + sm[(2*g+1)*WS +: WS];
        end
    endgenerate
    reg [SPW-1:0] sp_mem [0:2*S-1];
    reg [SPW-1:0] rs;
    reg [WS-1:0]  ws_q;
    reg [LT-1:0]  pc;
    reg           ppar;
    wire [SPW-1:0] rs_n = first_w(pc) ? ws_q : rs + ws_q;
    always @(posedge clk) begin
        p_v <= !reset && p_now;
        p_d <= pw;
        ws_q <= sm[WS +: WS];
        if (reset) begin pc <= 0; ppar <= 0; end
        else if (p_v) begin
            rs <= rs_n;
            pc <= pc + 1'b1;
            if (last_w(pc)) sp_mem[{ppar, pc[LT-1:LW]}] <= rs_n;
            if (pc == T - 1) ppar <= ~ppar;
        end
    end

    // xa collects one factor for each of the S rows: alpha of the row, or its reciprocal before the final phase.
    // Row r is at entry r. Entries S to I-1 are 0 when S < I.
    reg  [I*XW-1:0] xa;
    wire [XW-1:0]   xa_c  = ex[Q*(PB+1) +: PB+1];
    wire            xa_cv = rdp[CL-1];
    wire [XW-1:0]   xa_f;
    wire            xa_fv;
    generate
        if (S < I) begin : xa_pad
            always @(posedge clk) begin
                if (xa_cv)      xa <= {{((I-S)*XW){1'b0}}, xa_c, xa[S*XW-1:XW]};
                else if (xa_fv) xa <= {{((I-S)*XW){1'b0}}, xa_f, xa[S*XW-1:XW]};
            end
        end else begin : xa_full
            always @(posedge clk) begin
                if (xa_cv)      xa <= {xa_c, xa[I*XW-1:XW]};
                else if (xa_fv) xa <= {xa_f, xa[I*XW-1:XW]};
            end
        end
    endgenerate

    // The carry: the factors of one block, from xa to the lanes. Before the final phase they are the reciprocals.
    wire [I*XW-1:0] cb;
    reg  [I*XW-1:0] al, cb_r;
    wire           c_go = (b_on && t == CL + 2) || ph == 2 || (ph == 3 && done_l);
    wire           al_ld = (running && t == 0 && sl >= 2) || (ph == 4 && done_e);   // after the last word's shift
    wire           al_sh;
    always @(posedge clk) if (c_go) cb_r <= xa;
    assign cb = cb_r;
    assign done_l = ph == 3;
    assign done_e = ph == 4;
    always @(posedge clk) begin
        if (al_ld) al <= cb;
        else if (al_sh) al <= al >> XW;
    end
    wire [XW-1:0] al_v = al[XW-1:0];                // the row's factor: alpha in E, the reciprocal in the final phase
    wire [25:0]   al_u = al_v;                      // the factor on a DSP port

    // Stage E: the accumulator. The final scale uses the same lanes.
    reg [TO*OS-1:0] oq_mem [0:T-1];
    reg [LWD-1:0]   l_mem  [0:S-1];
    reg [TO*OS-1:0] oq_q;
    reg [LWD-1:0]   lq_r;
    wire            e0 = e_on || f_on;
    reg             e1, e2, e3, e4, first1, fin1, fin2, fin3, fin4, ep1, ep2;
    reg [LT-1:0]    ta1, ta2, ta3, ta4;
    wire [LR-1:0]   l_ra = (ph == 1) ? f[LR-1:0] : t[LT-1:LW];
    always @(posedge clk) begin
        oq_q <= oq_mem[t];
        lq_r <= l_mem[l_ra];
        e1 <= !reset && e0;  e2 <= !reset && e1;  e3 <= !reset && e2;  e4 <= !reset && e3;
        first1 <= e_on && sl == 2;
        fin1 <= f_on;  fin2 <= fin1;  fin3 <= fin2;  fin4 <= fin3;
        ep1 <= sl[0];  ep2 <= ep1;
        ta1 <= t;  ta2 <= ta1;  ta3 <= ta2;  ta4 <= ta3;
    end
    assign al_sh = e1 && last_w(ta1);
    assign op_rd = e3 && !fin3;

    // A lane: o x the factor, with the rounding in the DSP. In E: o' = ((alpha o + 2^(PB-1)) >> PB) + the rounded
    // o_part. In the final phase: O = sat((o x the reciprocal + 2^(FS-1)) >> FS).
    wire [35:0]      rnd = fin1 ? RNDF : RNDE;
    wire [63:0]      res [0:TO-1];
    wire [TO*OS-1:0] oq_w;
    generate
        for (g = 0; g < TO; g = g + 1) begin : lane
            wire [OS-1:0] ob = oq_q[g*OS +: OS];
            mult_add_int_27x27 u (.clk(clk), .reset(reset), .mode_sigs(12'd0),
                .ax(first1 ? {OS{1'b0}} : ob), .ay({1'b0, al_u}), .bx(rnd),
                .result(res[g]), .chainout(), .scanout());
            wire signed [OS-1:0] r_s  = res[g][PB +: OS];
            wire signed [OW-1:0] op_s = op_d[g*OW +: OW];
            wire signed [OS-1:0] op_r = op_s >>> SO;
            reg  signed [OS-1:0] onew;
            if (SO > 0) begin : rnd_o
                always @(posedge clk) onew <= r_s + op_r + op_s[SO-1];
            end else begin : no_rnd
                always @(posedge clk) onew <= r_s + op_r;
            end
            assign oq_w[g*OS +: OS] = onew;
            always @(posedge clk) y_d[g*OB +: OB] <= sato(res[g][52:0]);
        end
    endgenerate
    always @(posedge clk) begin
        y_v <= !reset && e3 && fin3;
        if (e4 && !fin4) oq_mem[ta4] <= oq_w;
    end

    // l' = ((alpha l + 2^(PB-1)) >> PB) + the row's sum of P: one row in WPR cycles. The DSP takes the low 26 bits of
    // l. The bits of l above them are multiplied in CLBs.
    wire [63:0]     res_l;
    reg  [SPW-1:0]  sp_q;
    wire [25:0]     l_lo = lq_r;
    mult_add_int_27x27 ul (.clk(clk), .reset(reset), .mode_sigs(12'd0),
        .ax(first1 ? 27'd0 : {1'b0, l_lo}), .ay({1'b0, al_u}), .bx(RNDE),
        .result(res_l), .chainout(), .scanout());
    wire [LWD+PB:0] l_pr;
    generate
        if (LWD > 26) begin : lhi
            reg [HW+PB:0] h1, h2;
            always @(posedge clk) begin
                h1 <= first1 ? {(HW+PB+1){1'b0}} : hmul(lq_r[LWD-1:26], al_v[PB:0]);
                h2 <= h1;
            end
            assign l_pr = res_l[LWD+PB:0] + {h2, 26'd0};
        end else begin : llo
            assign l_pr = res_l[LWD+PB:0];
        end
    endgenerate
    wire [LWD-1:0] l_new = l_pr[LWD+PB-1:PB] + sp_q;
    always @(posedge clk) begin
        sp_q <= sp_mem[{ep2, ta2[LT-1:LW]}];
        if (e3 && !fin3 && first_w(ta3)) l_mem[ta3[LT-1:LW]] <= l_new;
    end

    // The reciprocal of l for the final scale. Phase 1 reads l of one row in each cycle. l has PB to PB + LN bits.
    // n_l is its top LCB bits, and k is the bits of l above PB. A divider of DW stages gives floor(2^(2 LCB - 1) / n_l).
    // The factor of the row is that quotient shifted left by LN - k: the lanes then use one constant shift, FS.
    reg            lq_v;
    reg  [RL-1:0]  lqp;                             // lq_v, 1 to RL cycles late
    wire [KW-1:0]  lk = lead(lq_r);
    wire [LWD-1:0] ln = lq_r >> lk;
    reg  [LCB-1:0] n_l;
    reg  [KW-1:0]  n_k;
    always @(posedge clk) begin
        lq_v <= ph == 1 && f < S;
        lqp  <= reset ? {RL{1'b0}} : {lqp[RL-2:0], lq_v};
        n_l  <= ln[PB-1:PB-LCB];
        n_k  <= lk;
    end
    wire [(DW+1)*DW-1:0]  dv_r, dv_q;               // the remainder and the quotient before each stage
    wire [(DW+1)*LCB-1:0] dv_l;
    wire [(DW+1)*KW-1:0]  dv_k;
    assign dv_r[DW-1:0]  = {2'b01, {(LCB-1){1'b0}}};
    assign dv_q[DW-1:0]  = {DW{1'b0}};
    assign dv_l[LCB-1:0] = n_l;
    assign dv_k[KW-1:0]  = n_k;
    generate
        for (g = 0; g < DW; g = g + 1) begin : dv
            wire [DW-1:0]  r_i = dv_r[g*DW +: DW];
            wire [LCB-1:0] l_i = dv_l[g*LCB +: LCB];
            wire [DW-1:0]  sb  = r_i - {1'b0, l_i};
            wire           ge  = r_i >= {1'b0, l_i};
            reg  [DW-1:0]  r_q, q_q;
            reg  [LCB-1:0] l_q;
            reg  [KW-1:0]  k_q;
            always @(posedge clk) begin
                r_q <= {ge ? sb[LCB-1:0] : r_i[LCB-1:0], 1'b0};
                q_q <= {dv_q[g*DW +: LCB], ge};
                l_q <= l_i;
                k_q <= dv_k[g*KW +: KW];
            end
            assign dv_r[(g+1)*DW +: DW]   = r_q;
            assign dv_q[(g+1)*DW +: DW]   = q_q;
            assign dv_l[(g+1)*LCB +: LCB] = l_q;
            assign dv_k[(g+1)*KW +: KW]   = k_q;
        end
    endgenerate
    wire [KW-1:0] rsh = LN - dv_k[DW*KW +: KW];
    reg  [RW-1:0] rr;
    always @(posedge clk) rr <= {{LN{1'b0}}, dv_q[DW*DW +: DW]} << rsh;
    assign xa_f  = rr;
    assign xa_fv = lqp[RL-1];
endmodule
