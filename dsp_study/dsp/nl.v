// dsp_study/dsp/nl.v — the EXP/LOG unit as tables.
// Function: it applies EXP or LOG to each int8 value of a window. MODE 2 is EXP. MODE 3 is LOG.
// Top module: nl_clb. Other module: nl_table, one table of 256 entries.
// Speed: one word in each cycle; 2 cycles through.
// Hardware: CLBs only.
// Test: tb/check_nl.py.
// scripts/gen_nl_table.py writes nl_table. Do not edit it.

// nl_table: One EXP or LOG table of 256 entries. scripts/gen_nl_table.py writes it. Do not edit it.
module nl_table #(
    parameter MODE = 2                      // 2 EXP, 3 LOG
) (
    input  wire [7:0] x,
    output wire [7:0] y
);
    function [7:0] exp8;
        input [7:0] v;
        case (v)
            8'h00: exp8 = 8'h01;  8'h01: exp8 = 8'h02;  8'h02: exp8 = 8'h05;  8'h03: exp8 = 8'h08;
            8'h04: exp8 = 8'h0d;  8'h05: exp8 = 8'h12;  8'h06: exp8 = 8'h19;  8'h07: exp8 = 8'h20;
            8'h08: exp8 = 8'h29;  8'h09: exp8 = 8'h32;  8'h0a: exp8 = 8'h3d;  8'h0b: exp8 = 8'h48;
            8'h0c: exp8 = 8'h55;  8'h0d: exp8 = 8'h62;  8'h0e: exp8 = 8'h71;  8'h0f: exp8 = 8'h80;
            8'h10: exp8 = 8'h91;  8'h11: exp8 = 8'ha2;  8'h12: exp8 = 8'hb5;  8'h13: exp8 = 8'hc8;
            8'h14: exp8 = 8'hdd;  8'h15: exp8 = 8'hf2;  8'h16: exp8 = 8'h09;  8'h17: exp8 = 8'h20;
            8'h18: exp8 = 8'h39;  8'h19: exp8 = 8'h52;  8'h1a: exp8 = 8'h6d;  8'h1b: exp8 = 8'h88;
            8'h1c: exp8 = 8'ha5;  8'h1d: exp8 = 8'hc2;  8'h1e: exp8 = 8'he1;  8'h1f: exp8 = 8'h00;
            8'h20: exp8 = 8'h21;  8'h21: exp8 = 8'h42;  8'h22: exp8 = 8'h65;  8'h23: exp8 = 8'h88;
            8'h24: exp8 = 8'had;  8'h25: exp8 = 8'hd2;  8'h26: exp8 = 8'hf9;  8'h27: exp8 = 8'h20;
            8'h28: exp8 = 8'h49;  8'h29: exp8 = 8'h72;  8'h2a: exp8 = 8'h9d;  8'h2b: exp8 = 8'hc8;
            8'h2c: exp8 = 8'hf5;  8'h2d: exp8 = 8'h22;  8'h2e: exp8 = 8'h51;  8'h2f: exp8 = 8'h80;
            8'h30: exp8 = 8'hb1;  8'h31: exp8 = 8'he2;  8'h32: exp8 = 8'h15;  8'h33: exp8 = 8'h48;
            8'h34: exp8 = 8'h7d;  8'h35: exp8 = 8'hb2;  8'h36: exp8 = 8'he9;  8'h37: exp8 = 8'h20;
            8'h38: exp8 = 8'h59;  8'h39: exp8 = 8'h92;  8'h3a: exp8 = 8'hcd;  8'h3b: exp8 = 8'h08;
            8'h3c: exp8 = 8'h45;  8'h3d: exp8 = 8'h82;  8'h3e: exp8 = 8'hc1;  8'h3f: exp8 = 8'h00;
            8'h40: exp8 = 8'h41;  8'h41: exp8 = 8'h82;  8'h42: exp8 = 8'hc5;  8'h43: exp8 = 8'h08;
            8'h44: exp8 = 8'h4d;  8'h45: exp8 = 8'h92;  8'h46: exp8 = 8'hd9;  8'h47: exp8 = 8'h20;
            8'h48: exp8 = 8'h69;  8'h49: exp8 = 8'hb2;  8'h4a: exp8 = 8'hfd;  8'h4b: exp8 = 8'h48;
            8'h4c: exp8 = 8'h95;  8'h4d: exp8 = 8'he2;  8'h4e: exp8 = 8'h31;  8'h4f: exp8 = 8'h80;
            8'h50: exp8 = 8'hd1;  8'h51: exp8 = 8'h22;  8'h52: exp8 = 8'h75;  8'h53: exp8 = 8'hc8;
            8'h54: exp8 = 8'h1d;  8'h55: exp8 = 8'h72;  8'h56: exp8 = 8'hc9;  8'h57: exp8 = 8'h20;
            8'h58: exp8 = 8'h79;  8'h59: exp8 = 8'hd2;  8'h5a: exp8 = 8'h2d;  8'h5b: exp8 = 8'h88;
            8'h5c: exp8 = 8'he5;  8'h5d: exp8 = 8'h42;  8'h5e: exp8 = 8'ha1;  8'h5f: exp8 = 8'h00;
            8'h60: exp8 = 8'h61;  8'h61: exp8 = 8'hc2;  8'h62: exp8 = 8'h25;  8'h63: exp8 = 8'h88;
            8'h64: exp8 = 8'hed;  8'h65: exp8 = 8'h52;  8'h66: exp8 = 8'hb9;  8'h67: exp8 = 8'h20;
            8'h68: exp8 = 8'h89;  8'h69: exp8 = 8'hf2;  8'h6a: exp8 = 8'h5d;  8'h6b: exp8 = 8'hc8;
            8'h6c: exp8 = 8'h35;  8'h6d: exp8 = 8'ha2;  8'h6e: exp8 = 8'h11;  8'h6f: exp8 = 8'h80;
            8'h70: exp8 = 8'hf1;  8'h71: exp8 = 8'h62;  8'h72: exp8 = 8'hd5;  8'h73: exp8 = 8'h48;
            8'h74: exp8 = 8'hbd;  8'h75: exp8 = 8'h32;  8'h76: exp8 = 8'ha9;  8'h77: exp8 = 8'h20;
            8'h78: exp8 = 8'h99;  8'h79: exp8 = 8'h12;  8'h7a: exp8 = 8'h8d;  8'h7b: exp8 = 8'h08;
            8'h7c: exp8 = 8'h85;  8'h7d: exp8 = 8'h02;  8'h7e: exp8 = 8'h81;  8'h7f: exp8 = 8'h00;
            8'h80: exp8 = 8'h81;  8'h81: exp8 = 8'h02;  8'h82: exp8 = 8'h85;  8'h83: exp8 = 8'h08;
            8'h84: exp8 = 8'h8d;  8'h85: exp8 = 8'h12;  8'h86: exp8 = 8'h99;  8'h87: exp8 = 8'h20;
            8'h88: exp8 = 8'ha9;  8'h89: exp8 = 8'h32;  8'h8a: exp8 = 8'hbd;  8'h8b: exp8 = 8'h48;
            8'h8c: exp8 = 8'hd5;  8'h8d: exp8 = 8'h62;  8'h8e: exp8 = 8'hf1;  8'h8f: exp8 = 8'h80;
            8'h90: exp8 = 8'h11;  8'h91: exp8 = 8'ha2;  8'h92: exp8 = 8'h35;  8'h93: exp8 = 8'hc8;
            8'h94: exp8 = 8'h5d;  8'h95: exp8 = 8'hf2;  8'h96: exp8 = 8'h89;  8'h97: exp8 = 8'h20;
            8'h98: exp8 = 8'hb9;  8'h99: exp8 = 8'h52;  8'h9a: exp8 = 8'hed;  8'h9b: exp8 = 8'h88;
            8'h9c: exp8 = 8'h25;  8'h9d: exp8 = 8'hc2;  8'h9e: exp8 = 8'h61;  8'h9f: exp8 = 8'h00;
            8'ha0: exp8 = 8'ha1;  8'ha1: exp8 = 8'h42;  8'ha2: exp8 = 8'he5;  8'ha3: exp8 = 8'h88;
            8'ha4: exp8 = 8'h2d;  8'ha5: exp8 = 8'hd2;  8'ha6: exp8 = 8'h79;  8'ha7: exp8 = 8'h20;
            8'ha8: exp8 = 8'hc9;  8'ha9: exp8 = 8'h72;  8'haa: exp8 = 8'h1d;  8'hab: exp8 = 8'hc8;
            8'hac: exp8 = 8'h75;  8'had: exp8 = 8'h22;  8'hae: exp8 = 8'hd1;  8'haf: exp8 = 8'h80;
            8'hb0: exp8 = 8'h31;  8'hb1: exp8 = 8'he2;  8'hb2: exp8 = 8'h95;  8'hb3: exp8 = 8'h48;
            8'hb4: exp8 = 8'hfd;  8'hb5: exp8 = 8'hb2;  8'hb6: exp8 = 8'h69;  8'hb7: exp8 = 8'h20;
            8'hb8: exp8 = 8'hd9;  8'hb9: exp8 = 8'h92;  8'hba: exp8 = 8'h4d;  8'hbb: exp8 = 8'h08;
            8'hbc: exp8 = 8'hc5;  8'hbd: exp8 = 8'h82;  8'hbe: exp8 = 8'h41;  8'hbf: exp8 = 8'h00;
            8'hc0: exp8 = 8'hc1;  8'hc1: exp8 = 8'h82;  8'hc2: exp8 = 8'h45;  8'hc3: exp8 = 8'h08;
            8'hc4: exp8 = 8'hcd;  8'hc5: exp8 = 8'h92;  8'hc6: exp8 = 8'h59;  8'hc7: exp8 = 8'h20;
            8'hc8: exp8 = 8'he9;  8'hc9: exp8 = 8'hb2;  8'hca: exp8 = 8'h7d;  8'hcb: exp8 = 8'h48;
            8'hcc: exp8 = 8'h15;  8'hcd: exp8 = 8'he2;  8'hce: exp8 = 8'hb1;  8'hcf: exp8 = 8'h80;
            8'hd0: exp8 = 8'h51;  8'hd1: exp8 = 8'h22;  8'hd2: exp8 = 8'hf5;  8'hd3: exp8 = 8'hc8;
            8'hd4: exp8 = 8'h9d;  8'hd5: exp8 = 8'h72;  8'hd6: exp8 = 8'h49;  8'hd7: exp8 = 8'h20;
            8'hd8: exp8 = 8'hf9;  8'hd9: exp8 = 8'hd2;  8'hda: exp8 = 8'had;  8'hdb: exp8 = 8'h88;
            8'hdc: exp8 = 8'h65;  8'hdd: exp8 = 8'h42;  8'hde: exp8 = 8'h21;  8'hdf: exp8 = 8'h00;
            8'he0: exp8 = 8'he1;  8'he1: exp8 = 8'hc2;  8'he2: exp8 = 8'ha5;  8'he3: exp8 = 8'h88;
            8'he4: exp8 = 8'h6d;  8'he5: exp8 = 8'h52;  8'he6: exp8 = 8'h39;  8'he7: exp8 = 8'h20;
            8'he8: exp8 = 8'h09;  8'he9: exp8 = 8'hf2;  8'hea: exp8 = 8'hdd;  8'heb: exp8 = 8'hc8;
            8'hec: exp8 = 8'hb5;  8'hed: exp8 = 8'ha2;  8'hee: exp8 = 8'h91;  8'hef: exp8 = 8'h80;
            8'hf0: exp8 = 8'h71;  8'hf1: exp8 = 8'h62;  8'hf2: exp8 = 8'h55;  8'hf3: exp8 = 8'h48;
            8'hf4: exp8 = 8'h3d;  8'hf5: exp8 = 8'h32;  8'hf6: exp8 = 8'h29;  8'hf7: exp8 = 8'h20;
            8'hf8: exp8 = 8'h19;  8'hf9: exp8 = 8'h12;  8'hfa: exp8 = 8'h0d;  8'hfb: exp8 = 8'h08;
            8'hfc: exp8 = 8'h05;  8'hfd: exp8 = 8'h02;  8'hfe: exp8 = 8'h01;  8'hff: exp8 = 8'h00;
            default: exp8 = 8'h00;
        endcase
    endfunction

    function [7:0] log8;
        input [7:0] v;
        case (v)
            8'h00: log8 = 8'hff;  8'h01: log8 = 8'h00;  8'h02: log8 = 8'h01;  8'h03: log8 = 8'h02;
            8'h04: log8 = 8'h03;  8'h05: log8 = 8'h04;  8'h06: log8 = 8'h05;  8'h07: log8 = 8'h06;
            8'h08: log8 = 8'h07;  8'h09: log8 = 8'h08;  8'h0a: log8 = 8'h09;  8'h0b: log8 = 8'h0a;
            8'h0c: log8 = 8'h0b;  8'h0d: log8 = 8'h0c;  8'h0e: log8 = 8'h0d;  8'h0f: log8 = 8'h0e;
            8'h10: log8 = 8'h0f;  8'h11: log8 = 8'h10;  8'h12: log8 = 8'h11;  8'h13: log8 = 8'h12;
            8'h14: log8 = 8'h13;  8'h15: log8 = 8'h14;  8'h16: log8 = 8'h15;  8'h17: log8 = 8'h16;
            8'h18: log8 = 8'h17;  8'h19: log8 = 8'h18;  8'h1a: log8 = 8'h19;  8'h1b: log8 = 8'h1a;
            8'h1c: log8 = 8'h1b;  8'h1d: log8 = 8'h1c;  8'h1e: log8 = 8'h1d;  8'h1f: log8 = 8'h1e;
            8'h20: log8 = 8'h1f;  8'h21: log8 = 8'h20;  8'h22: log8 = 8'h21;  8'h23: log8 = 8'h22;
            8'h24: log8 = 8'h23;  8'h25: log8 = 8'h24;  8'h26: log8 = 8'h25;  8'h27: log8 = 8'h26;
            8'h28: log8 = 8'h27;  8'h29: log8 = 8'h28;  8'h2a: log8 = 8'h29;  8'h2b: log8 = 8'h2a;
            8'h2c: log8 = 8'h2b;  8'h2d: log8 = 8'h2c;  8'h2e: log8 = 8'h2d;  8'h2f: log8 = 8'h2e;
            8'h30: log8 = 8'h2f;  8'h31: log8 = 8'h30;  8'h32: log8 = 8'h31;  8'h33: log8 = 8'h32;
            8'h34: log8 = 8'h33;  8'h35: log8 = 8'h34;  8'h36: log8 = 8'h35;  8'h37: log8 = 8'h36;
            8'h38: log8 = 8'h37;  8'h39: log8 = 8'h38;  8'h3a: log8 = 8'h39;  8'h3b: log8 = 8'h3a;
            8'h3c: log8 = 8'h3b;  8'h3d: log8 = 8'h3c;  8'h3e: log8 = 8'h3d;  8'h3f: log8 = 8'h3e;
            8'h40: log8 = 8'h3f;  8'h41: log8 = 8'h40;  8'h42: log8 = 8'h41;  8'h43: log8 = 8'h42;
            8'h44: log8 = 8'h43;  8'h45: log8 = 8'h44;  8'h46: log8 = 8'h45;  8'h47: log8 = 8'h46;
            8'h48: log8 = 8'h47;  8'h49: log8 = 8'h48;  8'h4a: log8 = 8'h49;  8'h4b: log8 = 8'h4a;
            8'h4c: log8 = 8'h4b;  8'h4d: log8 = 8'h4c;  8'h4e: log8 = 8'h4d;  8'h4f: log8 = 8'h4e;
            8'h50: log8 = 8'h4f;  8'h51: log8 = 8'h50;  8'h52: log8 = 8'h51;  8'h53: log8 = 8'h52;
            8'h54: log8 = 8'h53;  8'h55: log8 = 8'h54;  8'h56: log8 = 8'h55;  8'h57: log8 = 8'h56;
            8'h58: log8 = 8'h57;  8'h59: log8 = 8'h58;  8'h5a: log8 = 8'h59;  8'h5b: log8 = 8'h5a;
            8'h5c: log8 = 8'h5b;  8'h5d: log8 = 8'h5c;  8'h5e: log8 = 8'h5d;  8'h5f: log8 = 8'h5e;
            8'h60: log8 = 8'h5f;  8'h61: log8 = 8'h60;  8'h62: log8 = 8'h61;  8'h63: log8 = 8'h62;
            8'h64: log8 = 8'h63;  8'h65: log8 = 8'h64;  8'h66: log8 = 8'h65;  8'h67: log8 = 8'h66;
            8'h68: log8 = 8'h67;  8'h69: log8 = 8'h68;  8'h6a: log8 = 8'h69;  8'h6b: log8 = 8'h6a;
            8'h6c: log8 = 8'h6b;  8'h6d: log8 = 8'h6c;  8'h6e: log8 = 8'h6d;  8'h6f: log8 = 8'h6e;
            8'h70: log8 = 8'h6f;  8'h71: log8 = 8'h70;  8'h72: log8 = 8'h71;  8'h73: log8 = 8'h72;
            8'h74: log8 = 8'h73;  8'h75: log8 = 8'h74;  8'h76: log8 = 8'h75;  8'h77: log8 = 8'h76;
            8'h78: log8 = 8'h77;  8'h79: log8 = 8'h78;  8'h7a: log8 = 8'h79;  8'h7b: log8 = 8'h7a;
            8'h7c: log8 = 8'h7b;  8'h7d: log8 = 8'h7c;  8'h7e: log8 = 8'h7d;  8'h7f: log8 = 8'h7e;
            8'h80: log8 = 8'h7f;  8'h81: log8 = 8'h80;  8'h82: log8 = 8'h81;  8'h83: log8 = 8'h82;
            8'h84: log8 = 8'h83;  8'h85: log8 = 8'h84;  8'h86: log8 = 8'h85;  8'h87: log8 = 8'h86;
            8'h88: log8 = 8'h87;  8'h89: log8 = 8'h88;  8'h8a: log8 = 8'h89;  8'h8b: log8 = 8'h8a;
            8'h8c: log8 = 8'h8b;  8'h8d: log8 = 8'h8c;  8'h8e: log8 = 8'h8d;  8'h8f: log8 = 8'h8e;
            8'h90: log8 = 8'h8f;  8'h91: log8 = 8'h90;  8'h92: log8 = 8'h91;  8'h93: log8 = 8'h92;
            8'h94: log8 = 8'h93;  8'h95: log8 = 8'h94;  8'h96: log8 = 8'h95;  8'h97: log8 = 8'h96;
            8'h98: log8 = 8'h97;  8'h99: log8 = 8'h98;  8'h9a: log8 = 8'h99;  8'h9b: log8 = 8'h9a;
            8'h9c: log8 = 8'h9b;  8'h9d: log8 = 8'h9c;  8'h9e: log8 = 8'h9d;  8'h9f: log8 = 8'h9e;
            8'ha0: log8 = 8'h9f;  8'ha1: log8 = 8'ha0;  8'ha2: log8 = 8'ha1;  8'ha3: log8 = 8'ha2;
            8'ha4: log8 = 8'ha3;  8'ha5: log8 = 8'ha4;  8'ha6: log8 = 8'ha5;  8'ha7: log8 = 8'ha6;
            8'ha8: log8 = 8'ha7;  8'ha9: log8 = 8'ha8;  8'haa: log8 = 8'ha9;  8'hab: log8 = 8'haa;
            8'hac: log8 = 8'hab;  8'had: log8 = 8'hac;  8'hae: log8 = 8'had;  8'haf: log8 = 8'hae;
            8'hb0: log8 = 8'haf;  8'hb1: log8 = 8'hb0;  8'hb2: log8 = 8'hb1;  8'hb3: log8 = 8'hb2;
            8'hb4: log8 = 8'hb3;  8'hb5: log8 = 8'hb4;  8'hb6: log8 = 8'hb5;  8'hb7: log8 = 8'hb6;
            8'hb8: log8 = 8'hb7;  8'hb9: log8 = 8'hb8;  8'hba: log8 = 8'hb9;  8'hbb: log8 = 8'hba;
            8'hbc: log8 = 8'hbb;  8'hbd: log8 = 8'hbc;  8'hbe: log8 = 8'hbd;  8'hbf: log8 = 8'hbe;
            8'hc0: log8 = 8'hbf;  8'hc1: log8 = 8'hc0;  8'hc2: log8 = 8'hc1;  8'hc3: log8 = 8'hc2;
            8'hc4: log8 = 8'hc3;  8'hc5: log8 = 8'hc4;  8'hc6: log8 = 8'hc5;  8'hc7: log8 = 8'hc6;
            8'hc8: log8 = 8'hc7;  8'hc9: log8 = 8'hc8;  8'hca: log8 = 8'hc9;  8'hcb: log8 = 8'hca;
            8'hcc: log8 = 8'hcb;  8'hcd: log8 = 8'hcc;  8'hce: log8 = 8'hcd;  8'hcf: log8 = 8'hce;
            8'hd0: log8 = 8'hcf;  8'hd1: log8 = 8'hd0;  8'hd2: log8 = 8'hd1;  8'hd3: log8 = 8'hd2;
            8'hd4: log8 = 8'hd3;  8'hd5: log8 = 8'hd4;  8'hd6: log8 = 8'hd5;  8'hd7: log8 = 8'hd6;
            8'hd8: log8 = 8'hd7;  8'hd9: log8 = 8'hd8;  8'hda: log8 = 8'hd9;  8'hdb: log8 = 8'hda;
            8'hdc: log8 = 8'hdb;  8'hdd: log8 = 8'hdc;  8'hde: log8 = 8'hdd;  8'hdf: log8 = 8'hde;
            8'he0: log8 = 8'hdf;  8'he1: log8 = 8'he0;  8'he2: log8 = 8'he1;  8'he3: log8 = 8'he2;
            8'he4: log8 = 8'he3;  8'he5: log8 = 8'he4;  8'he6: log8 = 8'he5;  8'he7: log8 = 8'he6;
            8'he8: log8 = 8'he7;  8'he9: log8 = 8'he8;  8'hea: log8 = 8'he9;  8'heb: log8 = 8'hea;
            8'hec: log8 = 8'heb;  8'hed: log8 = 8'hec;  8'hee: log8 = 8'hed;  8'hef: log8 = 8'hee;
            8'hf0: log8 = 8'hef;  8'hf1: log8 = 8'hf0;  8'hf2: log8 = 8'hf1;  8'hf3: log8 = 8'hf2;
            8'hf4: log8 = 8'hf3;  8'hf5: log8 = 8'hf4;  8'hf6: log8 = 8'hf5;  8'hf7: log8 = 8'hf6;
            8'hf8: log8 = 8'hf7;  8'hf9: log8 = 8'hf8;  8'hfa: log8 = 8'hf9;  8'hfb: log8 = 8'hfa;
            8'hfc: log8 = 8'hfb;  8'hfd: log8 = 8'hfc;  8'hfe: log8 = 8'hfd;  8'hff: log8 = 8'hfe;
            default: log8 = 8'h00;
        endcase
    endfunction

    generate
        if (MODE == 2) begin : g_exp
            assign y = exp8(x);
        end else if (MODE == 3) begin : g_log
            assign y = log8(x);
        end else begin : g_bad_param
            nl_table_mode_outside_domain u_bad ();
        end
    endgenerate
endmodule

// nl_clb: The EXP/LOG unit as tables: Q tables, one for each byte of the word. One word in each cycle.
module nl_clb #(                              // one parameter on each line: the top generator reads this header
    parameter E = 64,                         // elements in one window
    parameter Q = 8,                          // values in one word
    parameter MODE = 2                        // 2 EXP, 3 LOG (the nl_dpe_control codes)
) (
    input  wire           clk,
    input  wire           reset,
    input  wire           in_v,
    input  wire [Q*8-1:0] in_d,
    output wire           in_rdy,
    output reg            out_v,
    output reg  [Q*8-1:0] out_d
);
    // Guard: a window has whole words, and MODE is EXP or LOG.
    generate
        if (Q < 1 || E < Q || E % Q != 0 || (MODE != 2 && MODE != 3)) begin : g_bad_param
            nl_clb_parameters_outside_domain u_bad ();
        end
    endgenerate

    assign in_rdy = 1'b1;
    reg           in_vq;                      // the input word, registered
    reg [Q*8-1:0] in_q;
    always @(posedge clk) begin
        in_vq <= !reset && in_v;
        in_q  <= in_d;
    end
    genvar g;
    generate
        for (g = 0; g < Q; g = g + 1) begin : lane
            wire [7:0] y;
            nl_table #(.MODE(MODE)) t (.x(in_q[g*8 +: 8]), .y(y));
            always @(posedge clk) out_d[g*8 +: 8] <= y;
        end
    endgenerate
    always @(posedge clk) out_v <= !reset && in_vq;
endmodule
