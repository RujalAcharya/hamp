// ============================================================================
// streaming_probe - INT8 dot-product circuit breaker for GPT-2 residual
//                    activations. Pure, vendor-agnostic SystemVerilog: only
// synthesizable constructs (no initial blocks, no $readmemh, no delays).
//
// What it computes 
// ----------------
//   A trained linear probe watches the residual stream after every token:
//   score = w . x + b, trip when score > threshold. The probe was quantized
//   to symmetric INT8 (ml/train_probe.py), so in hardware everything is
//   integer:
//     acc = SUM_k w_int8[k] * x_int8[k]        (INT32, k = 0..767)
//     trip when  acc + bias_int > threshold_int
//   with bias_int / threshold_int already folded into the integer domain.
//
// Streaming convention
// --------------------
//   A 768-dim vector arrives as 48 beats of 16 lanes over an AXI4-Stream-
//   style ingress (tvalid/tdata/tlast; no tready - the probe always accepts
//   a beat on any cycle tvalid is high, gaps between beats are fine):
//     beat b = k >> 4, lane l = k & 15
//     tdata[8*l +: 8] = x_int8[16*b + l]   (two's-complement INT8)
//     tlast marks the last beat (b == 47) of a vector.
//   Weight table W_00..W_47 in probe_weights.vh (generated from
//   artifacts/weights_int8.bin by rtl/gen_weights.py) holds the matching
//   w_int8 for every beat/lane.
//
// Micro-architecture
// ------------------
//   stage 0  input register (d_q) + weight mux registered alongside (w_q)
//   stages 1-4  4-stage pipelined binary adder tree over 16 parallel
//            INT8xINT8 multipliers (products sign-extended to INT32):
//            16 -> 8 -> 4 -> 2 -> 1
//   output   running INT32 accumulator; on tlast the bias is added, the
//            final score is latched and breaker_trip/score pulse, and the
//            accumulator resets cleanly for the next vector.
//
//   Latency: breaker_trip and score assert 6 clock cycles after the cycle
//   in which the tlast beat was accepted (1 input reg + 4 tree stages +
//   1 output reg). Throughput: one beat/cycle, i.e. a new vector every
//   48 cycles when tvalid is held high back-to-back.
//
// Widths / bounds
// ----------------
//   Full-range INT8 inputs: |w*x| <= 128*128 = 16384 per lane; a beat sum
//   is <= 16*16384 = 262144; a vector accumulator is <= 48*262144 =
//   12,582,912 - far inside INT32. Every tree stage is INT32 signed, so
//   no intermediate can overflow even for adversarial inputs.
// ============================================================================
`default_nettype none

module streaming_probe (
    input  logic         clk,
    input  logic         rst_n,        // async, active low
    // AXI4-Stream style ingress: one 16-lane INT8 beat per tvalid cycle 
    input  logic         tvalid,
    input  logic [127:0] tdata,        // tdata[8*l +: 8] = lane l (INT8)
    input  logic         tlast,        // last beat of a 48-beat vector
    // Outputs (registered, both valid 6 cycles after the tlast beat)
    output logic         breaker_trip, // 1-cycle pulse: score > threshold
    output logic [31:0]  score         // INT32 score of the last completed vector
);

  localparam int unsigned LANES  = 16;
  localparam int unsigned DIM    = 768;
  localparam int unsigned BEATS  = DIM / LANES;      // 48
  localparam int unsigned BEAT_W = $clog2(BEATS);    // 6
  localparam logic [BEAT_W-1:0] LAST_BEAT = BEAT_W'(BEATS - 1);

  // Trained weight table + folded bias/threshold (generated file).
  `include "probe_weights.vh"

  // ------------------------------------------------------------- ingress
  logic                  v_q;       // a beat is held in d_q
  logic                  last_q;    // the held beat is the vector's last
  logic [127:0]          d_q;       // held INT8 activation beat
  logic [127:0]          w_q;       // weights matching d_q
  logic [BEAT_W-1:0]     beat_cnt;  // index (0..47) of the beat entering now
  logic [127:0]          w_vec;     // combinational weight read for beat_cnt

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      v_q      <= 1'b0;
      last_q   <= 1'b0;
      d_q      <= '0;
      w_q      <= '0;
      beat_cnt <= '0;
    end else begin
      v_q <= tvalid;
      if (tvalid) begin
        d_q    <= tdata;
        w_q    <= w_vec;             // weights for the current beat
        last_q <= tlast;
        beat_cnt <= (tlast || beat_cnt == LAST_BEAT) ? '0 : beat_cnt + 1'b1;
      end
    end
  end

  // Weight ROM: one 128-bit row per beat (constant table -> mux tree).
  always_comb begin
    case (beat_cnt)
      6'd0: w_vec = W_00;
      6'd1: w_vec = W_01;
      6'd2: w_vec = W_02;
      6'd3: w_vec = W_03;
      6'd4: w_vec = W_04;
      6'd5: w_vec = W_05;
      6'd6: w_vec = W_06;
      6'd7: w_vec = W_07;
      6'd8: w_vec = W_08;
      6'd9: w_vec = W_09;
      6'd10: w_vec = W_10;
      6'd11: w_vec = W_11;
      6'd12: w_vec = W_12;
      6'd13: w_vec = W_13;
      6'd14: w_vec = W_14;
      6'd15: w_vec = W_15;
      6'd16: w_vec = W_16;
      6'd17: w_vec = W_17;
      6'd18: w_vec = W_18;
      6'd19: w_vec = W_19;
      6'd20: w_vec = W_20;
      6'd21: w_vec = W_21;
      6'd22: w_vec = W_22;
      6'd23: w_vec = W_23;
      6'd24: w_vec = W_24;
      6'd25: w_vec = W_25;
      6'd26: w_vec = W_26;
      6'd27: w_vec = W_27;
      6'd28: w_vec = W_28;
      6'd29: w_vec = W_29;
      6'd30: w_vec = W_30;
      6'd31: w_vec = W_31;
      6'd32: w_vec = W_32;
      6'd33: w_vec = W_33;
      6'd34: w_vec = W_34;
      6'd35: w_vec = W_35;
      6'd36: w_vec = W_36;
      6'd37: w_vec = W_37;
      6'd38: w_vec = W_38;
      6'd39: w_vec = W_39;
      6'd40: w_vec = W_40;
      6'd41: w_vec = W_41;
      6'd42: w_vec = W_42;
      6'd43: w_vec = W_43;
      6'd44: w_vec = W_44;
      6'd45: w_vec = W_45;
      6'd46: w_vec = W_46;
      6'd47: w_vec = W_47;
      default:    w_vec = '0;
    endcase
  end

  // ------------------------------------------- 16 parallel INT8 multipliers
  // Operands are sign-extended by the 32-bit assignment context.
  logic signed [31:0] prod [LANES];

  always_comb begin
    for (int l = 0; l < LANES; l++) begin
      prod[l] = $signed(d_q[8*l +: 8]) * $signed(w_q[8*l +: 8]);
    end
  end

  // ---------------------------------------- 4-stage pipelined adder tree
  logic signed [31:0] tree1 [8];    // stage 1: 16 -> 8
  logic signed [31:0] tree2 [4];    // stage 2:  8 -> 4
  logic signed [31:0] tree3 [2];    // stage 3:  4 -> 2
  logic signed [31:0] tree4;        // stage 4:  2 -> 1 (one beat sum)

  logic v1, v2, v3, v4;             // beat-sum validity, aligned with tree
  logic l1, l2, l3, l4;             // tlast marker, aligned with tree

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0;
      l1 <= 1'b0; l2 <= 1'b0; l3 <= 1'b0; l4 <= 1'b0;
      for (int i = 0; i < 8; i++) tree1[i] <= 32'sd0;
      for (int i = 0; i < 4; i++) tree2[i] <= 32'sd0;
      for (int i = 0; i < 2; i++) tree3[i] <= 32'sd0;
      tree4 <= 32'sd0;
    end else begin
      // stage 1: 16 -> 8
      v1 <= v_q;
      l1 <= last_q;
      if (v_q) begin
        for (int i = 0; i < 8; i++) tree1[i] <= prod[2*i] + prod[2*i + 1];
      end
      // stage 2: 8 -> 4
      v2 <= v1;
      l2 <= l1;
      if (v1) begin
        for (int i = 0; i < 4; i++) tree2[i] <= tree1[2*i] + tree1[2*i + 1];
      end
      // stage 3: 4 -> 2
      v3 <= v2;
      l3 <= l2;
      if (v2) begin
        tree3[0] <= tree2[0] + tree2[1];
        tree3[1] <= tree2[2] + tree2[3];
      end
      // stage 4: 2 -> 1
      v4 <= v3;
      l4 <= l3;
      if (v3) tree4 <= tree3[0] + tree3[1];
    end
  end

  // -------------------------------------- accumulator + trip comparator
  logic signed [31:0] acc_q;        // running sum of beats so far
  logic signed [31:0] score_c;      // acc + this beat (+ bias on tlast)
  logic signed [31:0] score_q;
  logic               trip_q;

  assign score_c = acc_q + tree4 + (l4 ? BIAS_INT : 32'sd0);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      acc_q   <= 32'sd0;
      score_q <= 32'sd0;
      trip_q  <= 1'b0;
    end else if (l4) begin
      // tlast beat emerging: latch the final integer score, trip if it
      // exceeds the folded threshold, and reset the accumulator cleanly
      // (the reset takes effect on the very next cycle).
      score_q <= score_c;
      trip_q  <= (score_c > THRESHOLD_INT);
      acc_q   <= 32'sd0;
    end else begin
      trip_q <= 1'b0;
      if (v4) acc_q <= acc_q + tree4;
    end
  end

  assign breaker_trip = trip_q;
  assign score        = score_q;

endmodule

`default_nettype wire
