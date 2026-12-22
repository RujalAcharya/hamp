// probe_weights.vh - AUTO-GENERATED, do not edit by hand.
// Source: artifacts/weights_int8.bin (sha256 07980349121c779b5f994532e322d5016f256a0705dabcf3299d21c694e0dc3a)
// dim=768, beats=48, lanes=16, s_w=0.000608776929, s_x=0.505747855
// bias_int=-5529, threshold_int=-156
// Regenerate: python rtl/gen_weights.py

localparam logic [127:0] W_00 = 128'h1011b524c3e522deefe3e639d729e231;
localparam logic [127:0] W_01 = 128'h013b09e33c3ae409e30c0206e51c0cba;
localparam logic [127:0] W_02 = 128'hf3eef3f2df010f3ac414c3f1ee31e433;
localparam logic [127:0] W_03 = 128'hced301e4fde8571534c91c2ce43dca1d;
localparam logic [127:0] W_04 = 128'hec2ae5de3996c300c6e106f7e5040bfd;
localparam logic [127:0] W_05 = 128'h2241fddd142bde2707fb1027f32020db;
localparam logic [127:0] W_06 = 128'he1ffefef0b081217f51a21f5f7000dfe;
localparam logic [127:0] W_07 = 128'hc90ff920ea0033ee0ff75cea10ff2f19;
localparam logic [127:0] W_08 = 128'hd911171822631a14060e1f4000f711e1;
localparam logic [127:0] W_09 = 128'h0e25bcf43508ec04deeb5af313c1f9fa;
localparam logic [127:0] W_10 = 128'hfc08e510212a3121030bdb3514121d42;
localparam logic [127:0] W_11 = 128'h16f87325f8dafb0b1e162e3af209e20e;
localparam logic [127:0] W_12 = 128'h21dd282702c6c7ed0fdd23130a3907f0;
localparam logic [127:0] W_13 = 128'hc5e5dcff053c08ddef2fe520d0faffb3;
localparam logic [127:0] W_14 = 128'h0c5535cf41d3e92c54df35092a01e202;
localparam logic [127:0] W_15 = 128'h055eef192120e729e429dcfcb2c2eddc;
localparam logic [127:0] W_16 = 128'hda12400bfa02161110b1d6b0f1d7c5f5;
localparam logic [127:0] W_17 = 128'h2ff81806f01d27db08161b19e6141537;
localparam logic [127:0] W_18 = 128'hb00a22ebec1cd83fd73df4d0f8fdfe1c;
localparam logic [127:0] W_19 = 128'he40122ef2f0cdb08d171f2fcede620de;
localparam logic [127:0] W_20 = 128'h0f1e0fcb12bef80ae50cf2cd16150bd2;
localparam logic [127:0] W_21 = 128'h17d7e6c329e90ef503d02207ec150b0f;
localparam logic [127:0] W_22 = 128'h1ae8f52a3709f405f605eebcf8212409;
localparam logic [127:0] W_23 = 128'h05fb0ed43efaf4d51d21192116d0dc22;
localparam logic [127:0] W_24 = 128'he9fdce05e904fabce00ae4230c1fdb18;
localparam logic [127:0] W_25 = 128'h4314f801eeff810534e6e24524b029a3;
localparam logic [127:0] W_26 = 128'h9afce910d6cc8523efddba10cd521400;
localparam logic [127:0] W_27 = 128'h062de62c18d7f9bd1e45c7e0c2d1c809;
localparam logic [127:0] W_28 = 128'he92330dff235a8bbdaff23203409142c;
localparam logic [127:0] W_29 = 128'he220d9eb07c31d65f04cdcfc0e08f325;
localparam logic [127:0] W_30 = 128'h6aaa3af4dfbc28040ee926f9cbeb0bfe;
localparam logic [127:0] W_31 = 128'hcf1529d516f2f7ecfb2528d9c13afbe6;
localparam logic [127:0] W_32 = 128'he70b45030af3ee4cd1f50203d5ee0bdb;
localparam logic [127:0] W_33 = 128'h2f42f2f1ec1f24e1ed06f6420117f1d8;
localparam logic [127:0] W_34 = 128'hfe0729df14ee161de9f4ff20df1d5b53;
localparam logic [127:0] W_35 = 128'h0323f60aef28c2cb0710ebeae1ee4809;
localparam logic [127:0] W_36 = 128'hef05f1e107d9e5ed1104ec0416fb15cb;
localparam logic [127:0] W_37 = 128'h0837f80a090840c3f3010eb23cdbc92a;
localparam logic [127:0] W_38 = 128'h1f130c02cdeae7def9ff0c302df31815;
localparam logic [127:0] W_39 = 128'h470dcd1126db19ecdb10c231c9e4d9b0;
localparam logic [127:0] W_40 = 128'hd00c24e0da2623c8fa23eaec48f38bf7;
localparam logic [127:0] W_41 = 128'h06bb08cd0735de37ff0935fefc113213;
localparam logic [127:0] W_42 = 128'h40f0c1081a1852f00216cb1a021cbee9;
localparam logic [127:0] W_43 = 128'heafbbe29201922f3d3f81bb919defed7;
localparam logic [127:0] W_44 = 128'he30d4504d7e5b802ca570930fb160fe6;
localparam logic [127:0] W_45 = 128'hf6def9e7fb610df3481d17f8d52feb10;
localparam logic [127:0] W_46 = 128'hec0908ccf1a9e6f15112e7c7c141f8f6;
localparam logic [127:0] W_47 = 128'h27bce712110a07da42f0dee7f9e2d825;

localparam logic signed [31:0] BIAS_INT = 32'hffffea67; // -5529
localparam logic signed [31:0] THRESHOLD_INT = 32'hffffff64; // -156
