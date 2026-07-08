# ============================================================
#  STEP 1 - Generate Synthetic EV Battery Dataset
#  Run:  python step1_generate_data.py
# ============================================================
import numpy as np
import pandas as pd

np.random.seed(42)
NUM_CELLS   = 96
NUM_SAMPLES = 3000

print("Generating EV battery dataset ...")

timestamps  = pd.date_range(start="2023-01-01", periods=NUM_SAMPLES, freq="10s")
speed       = np.clip(np.cumsum(np.random.randn(NUM_SAMPLES)*2) % 100, 0, 100)
current     = -20 + 40*np.random.rand(NUM_SAMPLES)
soc         = np.clip(80 - np.cumsum(np.abs(current))*0.003, 10, 100)
insulation  = 500 + np.random.randn(NUM_SAMPLES)*20
temperature = 25  + np.random.randn(NUM_SAMPLES)*5

nominal_v   = 3.0 + soc/100*1.2
offsets     = np.random.randn(NUM_CELLS)*0.01
voltages    = np.outer(nominal_v, np.ones(NUM_CELLS)) + offsets
voltages   += np.random.randn(NUM_SAMPLES, NUM_CELLS)*0.005

# inject faults
FAULT_START = 2000
for cell in [7, 50, 85]:
    voltages[FAULT_START:, cell] += np.linspace(0, 0.25, NUM_SAMPLES-FAULT_START)
for cell in [32, 69]:
    voltages[FAULT_START:, cell] += np.linspace(0, 0.10, NUM_SAMPLES-FAULT_START)

data = {"timestamp": timestamps,
        "speed_kmh": np.round(speed, 2),
        "current_A": np.round(current, 3),
        "soc_pct":   np.round(soc, 2),
        "insulation_kohm": np.round(insulation, 1),
        "temperature_C":   np.round(temperature, 2)}

for i in range(NUM_CELLS):
    data[f"cell_{i+1:03d}_V"] = np.round(voltages[:, i], 4)

df = pd.DataFrame(data)
df.to_csv("data/battery_data.csv", index=False)
print(f"Saved data/battery_data.csv  ({len(df)} rows, {len(df.columns)} cols)")
print("Faulty cells: 8,51,86 (severe)  33,70 (moderate)")
print("Next: python step2_train_model.py")
