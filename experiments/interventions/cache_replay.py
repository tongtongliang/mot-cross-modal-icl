"""Recompute the three paired interventions in Table 1, with the original frozen weights."""
from pathlib import Path
import csv
import io
import json
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from study import torch, np, MoT, SEEDS, masks, dataset, compiled, batched, timings, mse
from confirm import WholeCache


@torch.inference_mode()
def main():
    out = HERE / "replay"
    out.mkdir(exist_ok=True)
    model = MoT().eval()
    cache = WholeCache(model)
    forward = compiled("forward", model)
    encode_a = compiled("A", cache.cache)
    encode_b = compiled("B", cache.bcache)
    read = compiled("read", cache.predict)
    vis, mask, _ = masks(7, 2)
    data, _ = dataset(4923171, 4096)
    cases = ["base", "remapA", "motion", "flipB"]
    inputs = {k:(data[k][:,:16]*vis).contiguous() for k in cases}
    targets = {k:data[k][:,16,1] for k in cases}
    assert torch.equal(targets["base"], targets["remapA"])
    assert all(torch.equal(inputs[k][:,15,1], inputs["base"][:,15,1]) for k in cases)
    expected = {}
    with (HERE / "results/replicate_effects.csv").open() as table:
        for row in csv.DictReader(table):
            if row["schedule"] == "late":
                expected[(int(row["seed"]), row["case"])] = row

    def a(k):
        return batched(encode_a, inputs[k][:,:,0].contiguous())

    def b(k):
        return batched(encode_b, inputs[k][:,:,1].contiguous())

    def run(aa, bb):
        return batched(lambda u,v,x: read(u,v,x,mask), aa, bb, inputs["base"][:,:,1].contiguous())

    results = []
    arrays = {f"truth_{k}":v.numpy() for k,v in targets.items()}
    with zipfile.ZipFile(ROOT / "weights/weights.zip") as archive:
        for seed in SEEDS:
            key = f"runs/cycle-late-mot-{seed}/model.pt"
            model.load_state_dict(torch.load(io.BytesIO(archive.read(key)), map_location="cpu", weights_only=True))
            original_a, original_b = a("base"), b("base")
            turn_a, flip_b = original_a.clone(), original_b.clone()
            turn_a[:,:,:,9] = a("motion")[:,:,:,9]
            flip_b[:,:,:,14] = b("flipB")[:,:,:,14]
            predictions = {"base":run(original_a, original_b),
                           "remapA":run(a("remapA"), original_b),
                           "motion":run(turn_a, original_b), "flipB":run(original_a, flip_b)}
            for case in cases:
                y = predictions[case]
                direct = batched(lambda x: forward(x,mask)[:,-1,1], inputs[case])
                diff = (direct-y).abs().max().item()
                assert diff < 2e-5
                metrics = dict(MSE=mse(y,targets[case]),
                               forecast_change=mse(y,predictions["base"]),
                               truth_change=mse(targets[case],targets["base"]))
                for m,val in metrics.items():
                    assert abs(val-float(expected[seed, case][m])) < 1e-6
                results.append(dict(seed=seed, case=case, **metrics,
                                    original_forecast_mse=mse(predictions["base"], targets[case]),
                                    max_replay_gap=diff))
                arrays[f"forecast_{seed}_{case}"] = y.numpy()
            print("Checked", seed, flush=True)
    np.savez_compressed(out / "forecasts.npz", **arrays)
    with (out / "metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    audit = {k:dict(calls=len(ts), first_seconds=ts[0],
                     median_seconds_after_three=float(np.median(ts[3:]))) for k,ts in timings.items()}
    (out / "timings.json").write_text(json.dumps(audit,indent=2)+"\n")
    for case in cases:
        print(case,{k:round(np.mean([r[k] for r in results if r["case"]==case]),6)
                    for k in ("truth_change","forecast_change","original_forecast_mse","MSE")})


if __name__ == "__main__":
    main()
