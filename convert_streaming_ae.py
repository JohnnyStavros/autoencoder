import json
import os

from myhdl import (
    block,
    always,
    always_seq,
    always_comb,
    Signal,
    ResetSignal,
    intbv,
)


# Fixed hardware assumptions
WINDOW = 288
STRIDE = 144
KERNEL = 7
FRAC_BITS = 12
DATA_WIDTH = 32
ACC_WIDTH = 64

Q_SCALE = 1 << FRAC_BITS
Q_MIN = -(1 << (DATA_WIDTH - 1))
Q_MAX = (1 << (DATA_WIDTH - 1)) - 1

# Layer dimensions for the supplied Keras model.
# Dropout has no weights and is omitted.
IN_LEN = (288, 144, 72, 72, 144)
IN_CH = (1, 32, 16, 16, 32)
OUT_LEN = (144, 72, 144, 288, 288)
OUT_CH = (32, 16, 16, 32, 1)
STRIDES = (2, 2, 2, 2, 1)
TRANSPOSE = (False, False, True, True, True)
PAD_LEFT = (2, 2, 2, 2, 3)


def q12(value):
    return int(round(float(value) * Q_SCALE))


def flatten_nested(value):
    """Flatten nested JSON lists into a tuple, for a MyHDL ROM."""
    out = []

    def visit(item):
        if isinstance(item, list):
            for element in item:
                visit(element)
        else:
            out.append(q12(item))

    visit(value)
    return tuple(out)


def read_and_check_export(path):
    with open(path, "r") as f:
        model = json.load(f)

    if int(model["time_steps"]) != WINDOW:
        raise ValueError("Expected a 288-point model")

    layers = model["layers"]
    if len(layers) != 5:
        raise ValueError("Expected five weighted convolution layers")

    expected_types = (
        "Conv1D",
        "Conv1D",
        "Conv1DTranspose",
        "Conv1DTranspose",
        "Conv1DTranspose",
    )

    for i, layer in enumerate(layers):
        if layer["type"] != expected_types[i]:
            raise ValueError(
                "Unexpected layer type at index {}: {}".format(
                    i, layer["type"]
                )
            )

        shape = tuple(layer["kernel_shape"])
        if shape[0] != KERNEL:
            raise ValueError(
                "Layer {} does not have a kernel size of 7".format(i)
            )

        wanted_stride = STRIDES[i]
        actual_stride = layer["config"]["strides"]
        if isinstance(actual_stride, list):
            actual_stride = actual_stride[0]
        if int(actual_stride) != wanted_stride:
            raise ValueError(
                "Layer {} has unexpected stride {}".format(i, actual_stride)
            )

        if layer["config"]["padding"] != "same":
            raise ValueError("All layers are expected to use same padding")

    return model


def make_roms(model):
    weight_words = []
    bias_words = []
    weight_offsets = []
    bias_offsets = []

    for layer in model["layers"]:
        weight_offsets.append(len(weight_words))
        bias_offsets.append(len(bias_words))
        weight_words.extend(flatten_nested(layer["kernel"]))
        bias_words.extend(q12(v) for v in layer["bias"])

    return (
        tuple(weight_words),
        tuple(bias_words),
        tuple(weight_offsets),
        tuple(bias_offsets),
    )


@block
def streaming_autoencoder(
    clk,
    reset,
    sample_valid,
    sample_q12,
    busy,
    overrun,
    result_valid,
    anomaly,
    mae_q12,
    model,
):
    """
    Streaming input:
      sample_q12: signed normalized sample in Q12
      sample_valid: one-cycle pulse for each accepted sample

    Output:
      result_valid: one-cycle pulse when a 288-point window is scored
      anomaly: result for that window
      mae_q12: mean absolute error in Q12 units

    The design accepts input samples continuously. If a new window completes
    while the inference engine is still busy, overrun is set and that window
    is dropped.
    """

    weights, biases, weight_offsets, bias_offsets = make_roms(model)

    if not weights or not biases:
        raise ValueError("JSON export contains no convolution parameters")

    # Intermediate activation memories. Maximum layer size is 288 * 32.
    MEM_WORDS = 288 * 32

    # FSM states
    S_IDLE = 0
    S_MAC = 1
    S_SCORE = 2

    # State/counter signals
    state = Signal(intbv(S_IDLE, min=0, max=3))
    layer = Signal(intbv(0, min=0, max=5))

    out_pos = Signal(intbv(0, min=0, max=288))
    out_ch = Signal(intbv(0, min=0, max=32))
    kernel_pos = Signal(intbv(0, min=0, max=7))
    in_ch = Signal(intbv(0, min=0, max=32))

    fill_count = Signal(intbv(0, min=0, max=WINDOW + 1))
    stride_count = Signal(intbv(0, min=0, max=STRIDE))
    score_index = Signal(intbv(0, min=0, max=WINDOW))

    # Input history and stable window snapshot
    history = [
        Signal(intbv(0, min=Q_MIN, max=Q_MAX + 1))
        for _ in range(WINDOW)
    ]
    snapshot = [
        Signal(intbv(0, min=Q_MIN, max=Q_MAX + 1))
        for _ in range(WINDOW)
    ]

    # Alternating intermediate activation memories
    mem_a = [
        Signal(intbv(0, min=Q_MIN, max=Q_MAX + 1))
        for _ in range(MEM_WORDS)
    ]
    mem_b = [
        Signal(intbv(0, min=Q_MIN, max=Q_MAX + 1))
        for _ in range(MEM_WORDS)
    ]

    acc = Signal(
        intbv(0, min=-(1 << (ACC_WIDTH - 1)), max=(1 << (ACC_WIDTH - 1)))
    )
    score_acc = Signal(intbv(0, min=0, max=(1 << ACC_WIDTH)))

    # ROM address/data signals
    w_addr = Signal(intbv(0, min=0, max=len(weights)))
    b_addr = Signal(intbv(0, min=0, max=len(biases)))
    w_data = Signal(intbv(0, min=Q_MIN, max=Q_MAX + 1))
    b_data = Signal(intbv(0, min=Q_MIN, max=Q_MAX + 1))

    # Layer configuration/control signals
    in_ch_limit = Signal(intbv(1, min=1, max=33))
    out_ch_limit = Signal(intbv(1, min=1, max=33))
    out_len_limit = Signal(intbv(1, min=1, max=289))

    source_index = Signal(intbv(0, min=0, max=WINDOW))
    source_valid = Signal(bool(0))
    source_data = Signal(intbv(0, min=Q_MIN, max=Q_MAX + 1))

    mac_total = Signal(
        intbv(0, min=-(1 << (ACC_WIDTH - 1)), max=(1 << (ACC_WIDTH - 1)))
    )
    scaled_result = Signal(
        intbv(0, min=-(1 << (ACC_WIDTH - 1)), max=(1 << (ACC_WIDTH - 1)))
    )
    activated_result = Signal(
        intbv(0, min=Q_MIN, max=Q_MAX + 1)
    )

    score_diff = Signal(intbv(0, min=-(1 << 32), max=(1 << 32)))
    score_abs = Signal(intbv(0, min=0, max=(1 << 32) + 1))
    score_total = Signal(intbv(0, min=0, max=(1 << ACC_WIDTH)))

    threshold_q12 = q12(model["threshold"])

    # Tuple-indexed ROMs are elaboration-time constants.
    WEIGHT_ROM = weights
    BIAS_ROM = biases

    @always(w_addr, b_addr)
    def rom_read():
        w_data.next = WEIGHT_ROM[int(w_addr)]
        b_data.next = BIAS_ROM[int(b_addr)]

    @always(
        state, layer, out_pos, out_ch, kernel_pos, in_ch,
        in_ch_limit, out_ch_limit, out_len_limit
    )
    def decode_layer_and_addresses():
        # Defaults prevent inferred latches.
        in_ch_limit.next = 1
        out_ch_limit.next = 1
        out_len_limit.next = 1
        w_addr.next = 0
        b_addr.next = 0
        source_index.next = 0
        source_valid.next = False

        if state == S_MAC:
            if layer == 0:
                in_ch_limit.next = 1
                out_ch_limit.next = 32
                out_len_limit.next = 144

                w_addr.next = (
                    weight_offsets[0]
                    + (int(kernel_pos) * 1 + int(in_ch)) * 32
                    + int(out_ch)
                )
                b_addr.next = bias_offsets[0] + int(out_ch)

                idx = int(out_pos) * 2 + int(kernel_pos) - 2
                # if 0 <= idx < 288:
                if 0 <= idx and idx < 288:
                    source_index.next = idx
                    source_valid.next = True

            elif layer == 1:
                in_ch_limit.next = 32
                out_ch_limit.next = 16
                out_len_limit.next = 72

                w_addr.next = (
                    weight_offsets[1]
                    + (int(kernel_pos) * 32 + int(in_ch)) * 16
                    + int(out_ch)
                )
                b_addr.next = bias_offsets[1] + int(out_ch)

                idx = int(out_pos) * 2 + int(kernel_pos) - 2
                # if 0 <= idx < 144:
                if 0 <= idx and idx < 144:
                    source_index.next = idx
                    source_valid.next = True

            elif layer == 2:
                in_ch_limit.next = 16
                out_ch_limit.next = 16
                out_len_limit.next = 144

                w_addr.next = (
                    weight_offsets[2]
                    + (int(kernel_pos) * 16 + int(out_ch)) * 16
                    + int(in_ch)
                )
                b_addr.next = bias_offsets[2] + int(out_ch)

                numerator = int(out_pos) + 2 - int(kernel_pos)
                if numerator >= 0 and (numerator % 2) == 0:
                    idx = numerator // 2
                    if idx < 72:
                        source_index.next = idx
                        source_valid.next = True

            elif layer == 3:
                in_ch_limit.next = 16
                out_ch_limit.next = 32
                out_len_limit.next = 288

                w_addr.next = (
                    weight_offsets[3]
                    + (int(kernel_pos) * 32 + int(out_ch)) * 16
                    + int(in_ch)
                )
                b_addr.next = bias_offsets[3] + int(out_ch)

                numerator = int(out_pos) + 2 - int(kernel_pos)
                if numerator >= 0 and (numerator % 2) == 0:
                    idx = numerator // 2
                    if idx < 144:
                        source_index.next = idx
                        source_valid.next = True

            else:
                in_ch_limit.next = 32
                out_ch_limit.next = 1
                out_len_limit.next = 288

                w_addr.next = (
                    weight_offsets[4]
                    + (int(kernel_pos) * 1 + int(out_ch)) * 32
                    + int(in_ch)
                )
                b_addr.next = bias_offsets[4] + int(out_ch)

                idx = int(out_pos) + 3 - int(kernel_pos)
                # if 0 <= idx < 288:
                if 0 <= idx and idx < 288:
                    source_index.next = idx
                    source_valid.next = True

    # @always_comb(state, layer, source_index, source_valid, snapshot, mem_a, mem_b)
    @always_comb
    def read_activation():
        source_data.next = 0

        if source_valid:
            if layer == 0:
                source_data.next = snapshot[int(source_index)]
            elif layer == 1:
                source_data.next = mem_a[int(source_index)]
            elif layer == 2:
                source_data.next = mem_b[int(source_index)]
            elif layer == 3:
                source_data.next = mem_a[int(source_index)]
            else:
                source_data.next = mem_b[int(source_index)]

    @always(acc, source_valid, source_data, w_data, b_data, layer)
    def datapath():
        if source_valid:
            mac_total.next = acc + source_data * w_data
        else:
            mac_total.next = acc

        scaled_result.next = (mac_total >> FRAC_BITS) + b_data

        # ReLU on the first four layers; final layer is linear.
        if layer != 4 and scaled_result < 0:
            activated_result.next = 0
        elif scaled_result > Q_MAX:
            activated_result.next = Q_MAX
        elif scaled_result < Q_MIN:
            activated_result.next = Q_MIN
        else:
            activated_result.next = scaled_result

        score_diff.next = (
            snapshot[int(score_index)] - mem_a[int(score_index)]
        )

        if score_diff < 0:
            score_abs.next = -score_diff
        else:
            score_abs.next = score_diff

        score_total.next = score_acc + score_abs

    @always_comb
    def status_outputs():
        busy.next = state != S_IDLE

    @always_seq(clk.posedge, reset=reset)
    def sequential():
        result_valid.next = False

        # Continuously maintain the most recent 288 samples.
        if sample_valid:
            for i in range(WINDOW - 1):
                history[i].next = history[i + 1]
            history[WINDOW - 1].next = sample_q12

            if fill_count < WINDOW:
                if fill_count == WINDOW - 1:
                    fill_count.next = WINDOW
                    stride_count.next = 0

                    if state == S_IDLE:
                        for i in range(WINDOW - 1):
                            snapshot[i].next = history[i + 1]
                        snapshot[WINDOW - 1].next = sample_q12

                        layer.next = 0
                        out_pos.next = 0
                        out_ch.next = 0
                        kernel_pos.next = 0
                        in_ch.next = 0
                        acc.next = 0
                        state.next = S_MAC
                    else:
                        overrun.next = True
                else:
                    fill_count.next = fill_count + 1

            else:
                if stride_count == STRIDE - 1:
                    stride_count.next = 0

                    if state == S_IDLE:
                        for i in range(WINDOW - 1):
                            snapshot[i].next = history[i + 1]
                        snapshot[WINDOW - 1].next = sample_q12

                        layer.next = 0
                        out_pos.next = 0
                        out_ch.next = 0
                        kernel_pos.next = 0
                        in_ch.next = 0
                        acc.next = 0
                        state.next = S_MAC
                    else:
                        overrun.next = True
                else:
                    stride_count.next = stride_count + 1

        if state == S_MAC:
            # Advance the one-MAC-per-clock reduction.
            if in_ch == in_ch_limit - 1 and kernel_pos == KERNEL - 1:
                acc.next = 0

                # Store this output activation in the alternating memories.
                if layer == 0:
                    mem_a[int(out_pos) * 32 + int(out_ch)].next = activated_result
                elif layer == 1:
                    mem_b[int(out_pos) * 16 + int(out_ch)].next = activated_result
                elif layer == 2:
                    mem_a[int(out_pos) * 16 + int(out_ch)].next = activated_result
                elif layer == 3:
                    mem_b[int(out_pos) * 32 + int(out_ch)].next = activated_result
                else:
                    mem_a[int(out_pos)].next = activated_result

                kernel_pos.next = 0
                in_ch.next = 0

                if out_ch == out_ch_limit - 1:
                    out_ch.next = 0

                    if out_pos == out_len_limit - 1:
                        out_pos.next = 0

                        if layer == 4:
                            score_index.next = 0
                            score_acc.next = 0
                            state.next = S_SCORE
                        else:
                            layer.next = layer + 1
                    else:
                        out_pos.next = out_pos + 1
                else:
                    out_ch.next = out_ch + 1

            else:
                acc.next = mac_total

                if in_ch == in_ch_limit - 1:
                    in_ch.next = 0
                    kernel_pos.next = kernel_pos + 1
                else:
                    in_ch.next = in_ch + 1

        elif state == S_SCORE:
            if score_index == WINDOW - 1:
                mae_q12.next = score_total // WINDOW
                anomaly.next = (
                    score_total > threshold_q12 * WINDOW
                )
                result_valid.next = True
                state.next = S_IDLE
            else:
                score_acc.next = score_total
                score_index.next = score_index + 1

    return (
        rom_read,
        decode_layer_and_addresses,
        read_activation,
        datapath,
        status_outputs,
        sequential,
    )


# ---- Load JSON and convert the design ----
model = read_and_check_export("autoencoder_export.json")

clk = Signal(bool(0))
reset = ResetSignal(0, active=0, isasync=False)

sample_valid = Signal(bool(0))
sample_q12 = Signal(intbv(0, min=Q_MIN, max=Q_MAX + 1))

busy = Signal(bool(0))
overrun = Signal(bool(0))
result_valid = Signal(bool(0))
anomaly = Signal(bool(0))
mae_q12 = Signal(intbv(0, min=0, max=(1 << 64)))

dut = streaming_autoencoder(
    clk,
    reset,
    sample_valid,
    sample_q12,
    busy,
    overrun,
    result_valid,
    anomaly,
    mae_q12,
    model,
)

os.makedirs("build", exist_ok=True)
dut.convert(
    hdl="Verilog",
    path="build",
    name="streaming_autoencoder",
)
print("Wrote build/streaming_autoencoder.v")