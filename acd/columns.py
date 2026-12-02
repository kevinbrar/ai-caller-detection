"""The only place that knows the real column names. Edit this file to fit the data.

Assumed shape: one row per turn. Only CALL_ID and TEXT are known for sure;
everything else here is a guess for the pilot to correct.
"""
import pandas as pd

CALL_ID = "AgentRecordingSessionID"
TEXT = "RedactedText"
SPEAKER = "Speaker"          # guess
CALLER_VALUE = "caller"      # guess: value of SPEAKER that marks the caller
START_MS = "StartMs"         # guess: turn start, milliseconds
END_MS = "EndMs"             # guess: turn end, milliseconds


def read_table(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def load_turns(path_or_df):
    """Return turns in the standard shape every other module expects:
    call_id, turn_idx, is_caller, text, start_ms, end_ms (sorted by call and time)."""
    raw = path_or_df if isinstance(path_or_df, pd.DataFrame) else read_table(path_or_df)
    df = pd.DataFrame({
        "call_id": raw[CALL_ID].astype(str),
        "is_caller": raw[SPEAKER].astype(str).str.lower() == CALLER_VALUE,
        "text": raw[TEXT].fillna("").astype(str),
        "start_ms": raw[START_MS].astype(float),
        "end_ms": raw[END_MS].astype(float),
    })
    df = df.sort_values(["call_id", "start_ms"], kind="stable").reset_index(drop=True)
    df["turn_idx"] = df.groupby("call_id").cumcount()
    return df


def load_labels(path):
    """Labels file: one row per call, columns call_id and label (1 = AI, 0 = human)."""
    lab = read_table(path)
    lab["call_id"] = lab["call_id"].astype(str)
    return lab.set_index("call_id")["label"].astype(int)
