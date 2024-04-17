STIM_COLS = [
    "num_block",
    "block_cond",
    "image_set",
    "num_trial",
    "seq_trial",
    "target",
    "resp",
    "stim_onset",
    "flipsec",
    "dur",
    "resp_onset",
    "nogo",
    "go",
]

PROBE_COLS = [
    "num_probe",
    "this_probetime",
    "startProbe",  # cross
    "endProbe",  # cross end
    "num_block",
    "this_blockcond",
    "num_trial",
    "q1_response_scanner",  # 49 = task, 50 = mw, 51 = mb, 52=no_memory
    "q2_response_scanner",  # 49 = room, 50 = personal, 51 = task
    "q3_response_scanner",  # 49 = valert, 50 = alert, 51 = sleepy, 52 = vsleepy,
    "q1_present",
    "q2_present",
    "q3_present",
    "q1_button",
    "q2_button",
    "q3_button",
    "q1_response",
    "q2_response",
    "q3_response",
]
