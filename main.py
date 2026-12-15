from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import Config
from src.data import group_split, load_dataset, save_dataset, software_fixture, write_csv_template


def main() -> None:
    parser = argparse.ArgumentParser(description="ENG401 — ML User Selection / EEE paneli")
    parser.add_argument("--config", default="configs/default.json")
    sub = parser.add_subparsers(dest="command", required=True)
    gui = sub.add_parser("gui", help="Kod yazmadan veri girişi ve eğitim paneli")
    gui.add_argument("--bundle", help="Hazır veri seti/model/görsel klasörünü aç")
    gui.add_argument("--pf", action="store_true", help="EEE PF-SUS sonuç panelini aç")
    template = sub.add_parser("template")
    template.add_argument("--out", default="data/raw/eee_template.csv")
    fixture = sub.add_parser("fixture", help="Yalnız yazılım testi için sentetik veri")
    fixture.add_argument("--out", default="data/raw/software_fixture.npz")
    demo = sub.add_parser("demo", help="Öğrenilebilir sentetik veri + eğitilmiş demo model + görseller")
    demo.add_argument("--groups", type=int, default=2000)
    demo.add_argument("--snr", type=float, nargs="+", default=[0, 5, 10, 15, 20])
    demo.add_argument("--out", default="outputs/demo")
    sim = sub.add_parser("simulate", help="Rayleigh + ZF + Exhaustive Search verisi, model ve görseller")
    sim.add_argument("--groups", type=int, default=2000)
    sim.add_argument("--snr", type=float, nargs="+", default=[0, 5, 10, 15, 20])
    sim.add_argument("--out", default="outputs/simulation")
    pf = sub.add_parser("pf-sus", help="EEE'nin 100 girdili, 10 kullanıcılı PF-SUS CSV setini eğit ve Top-4 dışa aktar")
    pf.add_argument("--input-dir", required=True)
    pf.add_argument("--pf-config", default="configs/pf_sus.json")
    pf.add_argument("--out", default="outputs/pf_sus")
    replay = sub.add_parser("replay", help="PF-SUS seçimlerini doğrula ve MLP'yi kendi hız geçmişiyle değerlendir")
    replay.add_argument("--bundle", default="outputs/pf_sus")
    replay.add_argument("--out", default="outputs/replay")
    prepare = sub.add_parser("prepare")
    prepare.add_argument("data")
    prepare.add_argument("--out", default="data/processed/prepared.npz")
    training = sub.add_parser("train")
    training.add_argument("data")
    training.add_argument("--out", default="outputs/models/default")
    for command in ("predict", "export-eee", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("data")
        p.add_argument("--model", default="outputs/models/default/model.pt")
        p.add_argument("--out", default=f"outputs/{command}")
        if command == "evaluate":
            p.add_argument("--results")
    args = parser.parse_args()
    try:
        config = Config.load(args.config)
        if args.command == "gui":
            from src.gui import run
            run(config, args.bundle, args.pf)
        elif args.command == "template":
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            write_csv_template(args.out, config)
            print(args.out)
        elif args.command == "fixture":
            save_dataset(software_fixture(config), args.out)
            print("YAZILIM TEST VERİSİ; fiziksel simülasyon/deney değildir:", args.out)
        elif args.command == "demo":
            from src.demo import build_demo
            summary = build_demo(config, args.out, args.groups, tuple(args.snr), progress=print)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        elif args.command == "simulate":
            from src.simulation import build_simulation
            summary = build_simulation(config, args.out, args.groups, tuple(args.snr), progress=print)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        elif args.command == "pf-sus":
            from src.pf_sus import PFConfig, run_pf_pipeline
            report = run_pf_pipeline(args.input_dir, args.out, PFConfig.load(args.pf_config), progress=print)
            print(json.dumps({key: report[key] for key in ("test_order", "train_rows", "validation_rows", "best_epoch", "handoff_zip")}, indent=2, ensure_ascii=False))
        elif args.command == "replay":
            from src.pf_replay import evaluate_bundle
            report = evaluate_bundle(args.bundle, args.out)
            print("Test  Yöntem          bit/s/Hz    Jain    En düşük")
            for tag, test in report["tests"].items():
                for name, row in test["methods"].items():
                    print(f"{tag:5} {name:15} {row['sum_rate']:8.3f} {row['jain']:7.3f} {row['min_user']:10.3f}")
            print(Path(args.out) / "replay.json")
        elif args.command == "prepare":
            data = load_dataset(args.data, config)
            split = group_split(data, config.seed)
            save_dataset(data, args.out)
            Path(args.out).with_suffix(".split.json").write_text(json.dumps({
                name: data.sample_id[ids].tolist() for name, ids in split.items()}, indent=2), encoding="utf-8")
            print(f"Doğrulandı: {len(data.H)} örnek. {args.out}")
        elif args.command == "train":
            from src.training import train
            report = train(load_dataset(args.data, config), config, args.out, progress=print)
            print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
        else:
            from src.training import Predictor
            from src.evaluation import evaluate, export_requests
            predictor = Predictor(args.model)
            data = load_dataset(args.data, config)
            if args.command == "evaluate":
                from src.plots import render_plots
                report = evaluate(data, predictor, args.out, args.results)
                render_plots(report, predictor.metadata["history"], Path(args.out) / "plots")
                print(json.dumps(report, indent=2, ensure_ascii=False))
            else:
                selected_data = predictor.test_data(data) if args.command == "export-eee" else data
                print(export_requests(selected_data, predictor.predict(selected_data), args.out))
    except (ValueError, OSError, KeyError, RuntimeError, NotImplementedError) as exc:
        parser.exit(1, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
