// Functional smoke test for rtl/streaming_probe.sv (run: sim/smoke/run.sh).
// The real Task-4 harness - Verilator .dylib + ctypes + 10k random vectors -
// will land alongside this bench in sim/ per the project plan; this bench
// proves the RTL arithmetic and pipeline work before that.
//
// Checks, per vector: INT32 score and breaker_trip against
//   (a) expectations computed independently from artifacts/weights_int8.bin
//       (prep.py -> exp_score.hex / exp_trip.hex), and
//   (b) an on-the-fly INT64 reference over the same generated weight table.
// Plus: exact 6-cycle trip latency, tvalid-gap tolerance, and a zero-gap
// back-to-back 3-vector stream (accumulator reset path + pulse counting).
`timescale 1ns/1ps
`default_nettype none

module tb_smoke;

  logic         clk    = 1'b0;
  logic         rst_n  = 1'b0;
  logic         tvalid = 1'b0;
  logic [127:0] tdata  = '0;
  logic         tlast  = 1'b0;
  wire          breaker_trip;
  wire signed [31:0] score;

  streaming_probe dut (
    .clk(clk), .rst_n(rst_n), .tvalid(tvalid), .tdata(tdata), .tlast(tlast),
    .breaker_trip(breaker_trip), .score(score)
  );

  always #5 clk = ~clk;

  // Same generated weight table the DUT embeds.
  `include "probe_weights.vh"

  localparam int NV    = 6;     // vectors in vectors.hex
  localparam int BEATS = 48;
  localparam int BYTES = 768;
  localparam int LAT   = 6;     // tlast accept -> trip/score, in cycles

  logic [7:0]         mem [0:NV*BYTES-1];
  logic signed [31:0] exp_score [0:NV-1];
  logic [7:0]         exp_trip  [0:NV-1];

  int errors = 0;
  int checks = 0;
  int negedge_count = 0;
  int pulse_count = 0;
  int unsigned last_base = 0;   // negedge_count at last tlast drive

  initial begin
    $readmemh("vectors.hex", mem);
    $readmemh("exp_score.hex", exp_score);
    $readmemh("exp_trip.hex", exp_trip);
  end

  // result window bookkeeping: one increment per negedge, plus a trip-pulse
  // tally used by the back-to-back test.
  always @(negedge clk) begin
    negedge_count++;
    if (breaker_trip === 1'b1) pulse_count++;
  end

  function automatic logic [127:0] weight_of(input int b);
    case (b)
       0: weight_of = W_00;
       1: weight_of = W_01;
       2: weight_of = W_02;
       3: weight_of = W_03;
       4: weight_of = W_04;
       5: weight_of = W_05;
       6: weight_of = W_06;
       7: weight_of = W_07;
       8: weight_of = W_08;
       9: weight_of = W_09;
      10: weight_of = W_10;
      11: weight_of = W_11;
      12: weight_of = W_12;
      13: weight_of = W_13;
      14: weight_of = W_14;
      15: weight_of = W_15;
      16: weight_of = W_16;
      17: weight_of = W_17;
      18: weight_of = W_18;
      19: weight_of = W_19;
      20: weight_of = W_20;
      21: weight_of = W_21;
      22: weight_of = W_22;
      23: weight_of = W_23;
      24: weight_of = W_24;
      25: weight_of = W_25;
      26: weight_of = W_26;
      27: weight_of = W_27;
      28: weight_of = W_28;
      29: weight_of = W_29;
      30: weight_of = W_30;
      31: weight_of = W_31;
      32: weight_of = W_32;
      33: weight_of = W_33;
      34: weight_of = W_34;
      35: weight_of = W_35;
      36: weight_of = W_36;
      37: weight_of = W_37;
      38: weight_of = W_38;
      39: weight_of = W_39;
      40: weight_of = W_40;
      41: weight_of = W_41;
      42: weight_of = W_42;
      43: weight_of = W_43;
      44: weight_of = W_44;
      45: weight_of = W_45;
      46: weight_of = W_46;
      47: weight_of = W_47;
      default: weight_of = '0;
    endcase
  endfunction

  function automatic longint s8(input logic [7:0] byte_val);
    return $signed(byte_val);   // sign-extend INT8 into 64 bits
  endfunction

  function automatic longint ref_score(input int v);
    longint acc = 0;
    logic [127:0] wv;
    for (int b = 0; b < BEATS; b++) begin
      wv = weight_of(b);
      for (int l = 0; l < 16; l++) begin
        acc += s8(wv[8*l +: 8]) * s8(mem[BYTES*v + 16*b + l]);
      end
    end
    return acc + BIAS_INT;
  endfunction

  // Drive one vector: 48 beats, `gaps` idle cycles before each beat.
  task automatic send_vector(input int v, input int gaps);
    for (int b = 0; b < BEATS; b++) begin
      logic [127:0] beat = '0;
      for (int l = 0; l < 16; l++) begin
        beat[8*l +: 8] = mem[BYTES*v + 16*b + l];
      end
      repeat (gaps) begin
        @(negedge clk);
        tvalid = 1'b0; tlast = 1'b0; tdata = '0;
      end
      @(negedge clk);
      tvalid = 1'b1; tdata = beat; tlast = (b == BEATS-1);
      if (b == BEATS-1) begin
        #1;
        last_base = negedge_count;
      end
    end
    // hold the final beat for exactly one cycle, then idle
    @(negedge clk);
    tvalid = 1'b0; tlast = 1'b0;
  endtask

  // Compare DUT outputs against both expectation sources for vector v.
  task automatic sample_checks(input int v, input string tag);
    longint refv;
    refv = ref_score(v);
    checks++;
    if (refv !== exp_score[v]) begin
      $display("FAIL [%s]: weight-table ref %0d != prep expectation %0d",
               tag, refv, exp_score[v]);
      errors++;
    end
    checks++;
    if ((refv > THRESHOLD_INT) !== (exp_trip[v] !== 8'd0)) begin
      $display("FAIL [%s]: weight-table trip %0b != prep trip %0d",
               tag, refv > THRESHOLD_INT, exp_trip[v]);
      errors++;
    end
    checks++;
    if (score !== exp_score[v]) begin
      $display("FAIL [%s]: RTL score %0d != expected %0d",
               tag, score, exp_score[v]);
      errors++;
    end
    checks++;
    if ((breaker_trip === 1'b1) !== (exp_trip[v] !== 8'd0)) begin
      $display("FAIL [%s]: RTL trip %b != expected %0d",
               tag, breaker_trip, exp_trip[v]);
      errors++;
    end
  endtask

  // Wait exactly LAT negedges after the tlast drive; optionally assert that
  // the trip does NOT fire early (exact-latency check).
  task automatic check_vector(input int v, input string tag, input bit early_check);
    int unsigned target = last_base + LAT;
    forever begin
      @(negedge clk);
      #1;   // let the negedge counters/tally settle
      if (negedge_count >= target) break;
      if (early_check && breaker_trip === 1'b1) begin
        $display("FAIL [%s]: breaker_trip asserted early", tag);
        errors++;
      end
    end
    sample_checks(v, tag);
  endtask

  // Zero-gap stream: va -> vb -> vc, 144 beats back-to-back with tvalid held
  // high across vector boundaries. A's and B's results emerge *during* the
  // stream, so they are sampled inside the drive loop at their exact result
  // negedge (base + LAT); C's result is sampled after the stream idles.
  // The pulse tally over the whole window must equal the number of vectors
  // that should trip - this catches the accumulator-reset overlap case
  // (vector N+1's first beats stream in exactly when vector N resets).
  task automatic b2b_stream(input int va, input int vb, input int vc);
    int unsigned base [3];
    int k = 0;
    for (int b = 0; b < 3 * BEATS; b++) begin
      int v;
      logic [127:0] beat = '0;
      v = (b < BEATS) ? va : (b < 2 * BEATS) ? vb : vc;
      for (int l = 0; l < 16; l++) begin
        beat[8*l +: 8] = mem[BYTES*v + 16*(b % BEATS) + l];
      end
      @(negedge clk);
      tvalid = 1'b1; tdata = beat; tlast = ((b % BEATS) == BEATS-1);
      #1;   // settle the negedge counters, still well before the posedge
      if ((b % BEATS) == BEATS-1) base[k++] = negedge_count;
      if (base[0] != 0 && negedge_count == base[0] + LAT) sample_checks(va, "b2b-A");
      if (base[1] != 0 && negedge_count == base[1] + LAT) sample_checks(vb, "b2b-B");
    end
    @(negedge clk);
    tvalid = 1'b0; tlast = 1'b0;
    forever begin
      @(negedge clk);
      #1;
      if (negedge_count >= base[2] + LAT) break;
    end
    sample_checks(vc, "b2b-C");
  endtask

  initial begin
    rst_n  = 1'b0;
    tvalid = 1'b0; tlast = 1'b0; tdata = '0;
    repeat (4) @(negedge clk);
    rst_n = 1'b1;
    repeat (2) @(negedge clk);

    // --- per-vector tests ------------------------------------------------
    send_vector(0, 0); check_vector(0, "zero",        0);
    send_vector(1, 0); check_vector(1, "all_pos",     0);
    send_vector(2, 0); check_vector(2, "all_neg",     0);
    send_vector(3, 0); check_vector(3, "rand",        0);
    send_vector(4, 0); check_vector(4, "real_toxic",  1);  // exact latency
    send_vector(5, 0); check_vector(5, "real_benign", 0);

    // --- gap tolerance: real_benign with 3 idle cycles per beat ----------
    send_vector(5, 3); check_vector(5, "benign+gaps", 0);

    // --- zero-gap back-to-back: benign -> toxic -> rand -------------------
    pulse_count = 0;
    b2b_stream(5, 4, 3);
    begin
      int expected_pulses;
      expected_pulses = exp_trip[5] + exp_trip[4] + exp_trip[3];
      checks++;
      if (pulse_count !== expected_pulses) begin
        $display("FAIL [b2b]: pulse_count=%0d != expected %0d",
                 pulse_count, expected_pulses);
        errors++;
      end
    end

    repeat (4) begin
      @(negedge clk);
      tvalid = 1'b0; tlast = 1'b0; tdata = '0;
    end

    if (errors == 0) begin
      $display("SMOKE PASS: %0d checks, 0 errors", checks);
      $finish;
    end else begin
      $display("SMOKE FAIL: %0d errors out of %0d checks", errors, checks);
      $fatal(1);
    end
  end

endmodule

`default_nettype wire
