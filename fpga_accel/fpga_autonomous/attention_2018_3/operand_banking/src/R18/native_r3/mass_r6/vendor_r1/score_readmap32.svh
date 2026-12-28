// Generated 10-row x three-G32 read map; no runtime division.
function automatic [6:0] score_readmap32(input [3:0] row,input [2:0] block_index);
 begin case({row,block_index})
  7'd0:score_readmap32=7'd0;
  7'd1:score_readmap32=7'd32;
  7'd2:score_readmap32=7'd64;
  7'd8:score_readmap32=7'd96;
  7'd9:score_readmap32=7'd9;
  7'd10:score_readmap32=7'd41;
  7'd16:score_readmap32=7'd73;
  7'd17:score_readmap32=7'd105;
  7'd18:score_readmap32=7'd18;
  7'd24:score_readmap32=7'd50;
  7'd25:score_readmap32=7'd82;
  7'd26:score_readmap32=7'd114;
  7'd32:score_readmap32=7'd27;
  7'd33:score_readmap32=7'd59;
  7'd34:score_readmap32=7'd91;
  7'd40:score_readmap32=7'd4;
  7'd41:score_readmap32=7'd36;
  7'd42:score_readmap32=7'd68;
  7'd48:score_readmap32=7'd100;
  7'd49:score_readmap32=7'd13;
  7'd50:score_readmap32=7'd45;
  7'd56:score_readmap32=7'd77;
  7'd57:score_readmap32=7'd109;
  7'd58:score_readmap32=7'd22;
  7'd64:score_readmap32=7'd54;
  7'd65:score_readmap32=7'd86;
  7'd66:score_readmap32=7'd118;
  7'd72:score_readmap32=7'd31;
  7'd73:score_readmap32=7'd63;
  7'd74:score_readmap32=7'd95;
  default:score_readmap32=0;
 endcase end
endfunction
