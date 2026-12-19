import pandas as pd

history = pd.read_parquet("history.parquet")
requests = pd.read_parquet("requests.parquet")

print("history ts min/max:", history["event_time_offset_us"].min(), history["event_time_offset_us"].max())
print("requests ts min/max:", requests["anchor_view_offset_us"].min(), requests["anchor_view_offset_us"].max())
print("доля history ПОСЛЕ max request ts:", (history["event_time_offset_us"] > requests["anchor_view_offset_us"].max()).mean())