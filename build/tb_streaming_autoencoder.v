module tb_streaming_autoencoder;

reg clk;
reg reset;
reg sample_valid;
reg [31:0] sample_q12;
wire busy;
wire overrun;
wire result_valid;
wire anomaly;
wire [63:0] mae_q12;

initial begin
    $from_myhdl(
        clk,
        reset,
        sample_valid,
        sample_q12
    );
    $to_myhdl(
        busy,
        overrun,
        result_valid,
        anomaly,
        mae_q12
    );
end

streaming_autoencoder dut(
    clk,
    reset,
    sample_valid,
    sample_q12,
    busy,
    overrun,
    result_valid,
    anomaly,
    mae_q12
);

endmodule
