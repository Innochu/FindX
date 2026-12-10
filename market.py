import numpy as np
from harness import df, log_loss, brier, reliability

split = np.datetime64("2022-07-01")
eval_mask = df["Date"].values >= split

m = df[eval_mask].copy()
m = m.dropna(subset=["PSCH", "PSCD", "PSCA"])

# decimal odds -> raw implied probabilities
inv_h = 1 / m["PSCH"]
inv_d = 1 / m["PSCD"]
inv_a = 1 / m["PSCA"]

overround = inv_h + inv_d + inv_a
p_home = (inv_h / overround).values          # devigged, proportional method
y = m["home_win"].values

print(f"n games: {len(p_home)}")
print(f"mean overround (vig): {overround.mean():.4f}")
print()
print(f"PINNACLE CLOSING LINE")
print(f"log loss: {log_loss(p_home, y):.4f}")
print(f"brier:    {brier(p_home, y):.4f}")
print()
print(reliability(p_home, y, bins=5).to_string(index=False))