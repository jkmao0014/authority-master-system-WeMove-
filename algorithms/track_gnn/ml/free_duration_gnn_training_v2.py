from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from free_duration_graph_data import FreeDurationGraphDataset, make_graph_loader, read_jsonl, sha256_file, sha256_value, write_json, write_jsonl
from free_duration_gnn_training import DevelopmentFreeDurationGNN, binary_metrics, move_batch, regression_metrics, set_deterministic_seed, train_class_weights


VERSION = "6.2.5-A-v1"
MODEL_VERSION = "free-duration-development-gnn-v2"
SEEDS = [20260909, 20260910]
REGRESSION_NAMES = ["effectiveMotionTime", "trajectoryLength", "score"]


@dataclass(frozen=True)
class ExperimentConfig:
    id: str
    description: str
    hidden_dim: int = 64
    layers: int = 2
    dropout: float = 0.1
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    max_epochs: int = 80
    patience: int = 12
    capture_weight: float = 1.0
    time_weight: float = 1.0
    trajectory_weight: float = 1.0
    score_weight: float = 1.0
    failure_weight: float = 0.25
    ranking_weight: float = 0.0
    focal_gamma: float = 0.0


def preregistered_configs(max_epochs: int = 80, patience: int = 12) -> list[ExperimentConfig]:
    common = {"max_epochs": max_epochs, "patience": patience}
    return [
        ExperimentConfig("C1-v1-baseline", "6.2.2全多任务基线", **common),
        ExperimentConfig("C2-phase623-recommended", "6.2.3推荐的32维捕获+时间配置", hidden_dim=32, dropout=.3,
                         trajectory_weight=0, score_weight=0, failure_weight=0, **common),
        ExperimentConfig("C3-pairwise-ranking", "推荐配置加组内时间排序损失", hidden_dim=32, dropout=.3,
                         trajectory_weight=0, score_weight=0, failure_weight=0, ranking_weight=.35, batch_size=64, **common),
        ExperimentConfig("C4-time-weighted", "提高有效运动时间回归权重", hidden_dim=48, dropout=.2,
                         time_weight=2, trajectory_weight=.25, score_weight=.5, failure_weight=.1, **common),
        ExperimentConfig("C5-focal-capture", "捕获头使用类别权重和focal调制", hidden_dim=48, dropout=.2,
                         focal_gamma=2, trajectory_weight=.5, score_weight=.5, failure_weight=.1, **common),
        ExperimentConfig("C6-simplified", "仅捕获和有效运动时间的简化多任务模型", hidden_dim=48, dropout=.1,
                         trajectory_weight=0, score_weight=0, failure_weight=0, **common),
    ]


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_read_split(input_dir: Path, split: str) -> list[dict[str, Any]]:
    if split not in {"train", "validation"}:
        raise PermissionError(f"阶段6.2.5-A禁止读取{split}标签；只允许train和validation")
    return read_jsonl(Path(input_dir) / f"{split}.jsonl")


def _embedded_hash(record: dict[str, Any]) -> str:
    payload = dict(record); payload.pop("sha256", None)
    return sha256_value(payload)


def _leakage(parts: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    leaks = []
    for field in ["taskFamilyId", "routeFamilyId", "routeLineageId"]:
        owners: dict[str, set[str]] = defaultdict(set)
        for split, rows in parts.items():
            for row in rows: owners[str(row[field])].add(split)
        leaks.extend({"field": field, "value": key, "splits": sorted(value)} for key, value in owners.items() if len(value) > 1)
    return leaks


def assert_no_test_outputs(output_dir: Path) -> None:
    if not output_dir.exists(): return
    forbidden = []
    for path in output_dir.rglob("*"):
        low = path.name.lower()
        if path.is_file() and "test" in low and ("prediction" in low or "metric" in low): forbidden.append(str(path))
    if forbidden: raise RuntimeError(f"发现被禁止的test-v2输出: {forbidden}")


def validate_inputs(input_dir: Path, output_dir: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    required = ["train.jsonl", "validation.jsonl", "vocabularies.json", "feature-schema.json",
                "train-normalization.json", "conversion-quality-report.json", "test-v2-lock.json", "test-v2.jsonl"]
    missing = [name for name in required if not (input_dir / name).is_file()]
    if missing: raise ValueError(f"6.2.5-A输入缺失: {missing}")
    report, lock = _json(input_dir / "conversion-quality-report.json"), _json(input_dir / "test-v2-lock.json")
    schema, vocab, norm = _json(input_dir / "feature-schema.json"), _json(input_dir / "vocabularies.json"), _json(input_dir / "train-normalization.json")
    rows = {split: safe_read_split(input_dir, split) for split in ["train", "validation"]}
    counts = {key: len(value) for key, value in rows.items()}
    if counts != {"train": 419, "validation": 92}: raise ValueError(f"冻结train/validation数量错误: {counts}")
    if report.get("passed") is not True or report.get("counts") != {"train": 419, "validation": 92, "test-v2": 89}: raise ValueError("6.2.4转换质量门禁未通过")
    for split in rows:
        if sha256_file(input_dir / f"{split}.jsonl") != report["outputHashes"][f"{split}.jsonl"]: raise ValueError(f"{split}哈希变化")
        if any(row.get("split") != split or row.get("formalTrainingEligible") is not False for row in rows[split]): raise ValueError(f"{split}资格或split错误")
    if _embedded_hash(schema) != schema.get("sha256") or vocab.get("fitSplit") != "train" or norm.get("fitSplit") != "train": raise ValueError("模式、词表或归一化保护失败")
    if _embedded_hash(norm) != norm.get("sha256"): raise ValueError("归一化哈希错误")
    train_id_hash = sha256_value(sorted(row["candidateId"] for row in rows["train"]))
    if norm.get("fitCandidateIdsSha256") != train_id_hash: raise ValueError("归一化不是由当前train拟合")
    leaks = _leakage(rows)
    if leaks or report.get("leakage"): raise ValueError(f"数据泄漏: {(leaks or report['leakage'])[:3]}")
    flat = rows["train"] + rows["validation"]
    if len({row["candidateId"] for row in flat}) != 511: raise ValueError("candidateId不唯一")
    lengths = Counter(len(row["nodeFeatures"]) for row in flat)
    if not set(lengths).issubset({3,4,5,6}) or not {3,4,5,6}.issubset(lengths): raise ValueError(f"路线长度覆盖错误: {lengths}")
    values = [v for row in flat for block in [row["nodeFeatures"], row["edgeFeatures"], [row["globalFeatures"]]] for vector in block for v in vector]
    if not all(math.isfinite(float(value)) for value in values): raise ValueError("特征存在NaN/Infinity")
    test_hash = sha256_file(input_dir / lock["graphFile"])
    if test_hash != lock["graphFileSha256"] or test_hash != report["outputHashes"]["test-v2.jsonl"]: raise ValueError("test-v2原始字节哈希变化")
    if _embedded_hash(lock) != lock.get("sha256") or not lock.get("frozen") or lock.get("predictionsGenerated") or lock.get("metricsComputed"): raise ValueError("test-v2锁状态或内嵌哈希非法")
    assert_no_test_outputs(output_dir)
    manifest = {"version": VERSION, "counts": counts, "validationOnlySelection": True, "testV2LabelsRead": False,
                "testV2HashBefore": test_hash, "testV2LockSha256": sha256_file(input_dir / "test-v2-lock.json"),
                "inputHashes": {name: sha256_file(input_dir / name) for name in required}, "lengthCounts": dict(sorted(lengths.items())),
                "dimensions": report["dimensions"], "unknowns": report["unknowns"], "leakage": [],
                "normalizationFitSplit": "train", "formalTrainingEligible": False, "passed": True}
    return manifest, rows


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i]); ranks = [0.0] * len(values)
    for rank, idx in enumerate(order, 1): ranks[idx] = float(rank)
    return ranks


def _pearson(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2: return None
    am, bm = statistics.fmean(a), statistics.fmean(b)
    den = math.sqrt(sum((x-am)**2 for x in a) * sum((y-bm)**2 for y in b))
    return None if den == 0 else sum((x-am)*(y-bm) for x,y in zip(a,b))/den


def _kendall(a: list[float], b: list[float]) -> float | None:
    c = d = 0
    for i in range(len(a)):
        for j in range(i+1, len(a)):
            p = (a[i]-a[j])*(b[i]-b[j]); c += p > 0; d += p < 0
    return None if c+d == 0 else (c-d)/(c+d)


def _ece(truth: list[int], probs: list[float], bins: int = 10) -> float:
    total = max(1, len(truth)); value = 0.0
    for i in range(bins):
        ids = [j for j,p in enumerate(probs) if i/bins <= p < (i+1)/bins or (i == bins-1 and p == 1)]
        if ids: value += len(ids)/total * abs(statistics.fmean(probs[j] for j in ids)-statistics.fmean(truth[j] for j in ids))
    return value


def _route_meta(row: dict[str, Any], schema: dict[str, Any], norm: dict[str, Any]) -> dict[str, Any]:
    names = schema["node"]["names"]; global_names = schema["global"]["names"]
    model_indices = [(i, n.removeprefix("model::")) for i,n in enumerate(names) if n.startswith("model::")]
    sequence = [max(model_indices, key=lambda item: node[item[0]])[1] for node in row["nodeFeatures"]]
    turns = [name for name in sequence if name in {"5.glb", "6.glb"}]
    route_type = "pure-straight" if not turns else "single-turn" if len(turns)==1 else "continuous-turn" if any(a in {"5.glb","6.glb"} and b in {"5.glb","6.glb"} for a,b in zip(sequence,sequence[1:])) else "mixed-straight-turn"
    raw_global = [value*std+mean for value,std,mean in zip(row["globalFeatures"], norm["global"]["std"], norm["global"]["mean"])]
    gd = dict(zip(global_names, raw_global))
    inventory = "-".join(f"{name.removeprefix('initialInventory.')}:{round(gd[name])}" for name in global_names if name.startswith("initialInventory."))
    return {"routeLength": len(sequence), "startModel": sequence[0], "routeType": route_type, "inventorySignature": inventory, "sequence": sequence}


def _pairwise_loss(pred: Tensor, truth: Tensor, groups: list[str]) -> Tensor:
    parts = []
    for group in sorted(set(groups)):
        ids = [i for i,g in enumerate(groups) if g == group]
        for left in range(len(ids)):
            for right in range(left+1, len(ids)):
                i,j = ids[left],ids[right]
                if abs(float(truth[i]-truth[j])) > 1e-6:
                    sign = torch.sign(truth[i]-truth[j]); parts.append(F.softplus(-sign*(pred[i]-pred[j])))
    return torch.stack(parts).mean() if parts else pred.sum()*0


def loss_for(outputs: dict[str, Tensor], batch: Any, weights: dict[str, Any], config: ExperimentConfig) -> tuple[Tensor, dict[str,float]]:
    mask = batch.label_mask; zero = outputs["captureLogit"].sum()*0
    logits, target = outputs["captureLogit"][mask[:,0]], batch.capture_labels[mask[:,0]]
    if logits.numel():
        base = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weights["capturePosWeight"].to(logits.device), reduction="none")
        if config.focal_gamma: base = base * (1-torch.where(target>0, torch.sigmoid(logits), 1-torch.sigmoid(logits))).pow(config.focal_gamma)
        capture = base.mean()
    else: capture = zero
    reg=[]
    for i in range(3):
        m=mask[:,i+2]; reg.append(F.mse_loss(outputs["regressionNormalized"][m,i], batch.regression_normalized[m,i]) if m.any() else zero)
    fm=mask[:,1]
    failure=F.cross_entropy(outputs["failureLogits"][fm], batch.failure_labels[fm], weight=weights["failureWeights"].to(logits.device)) if fm.any() else zero
    ranking=_pairwise_loss(outputs["regressionNormalized"][:,0], batch.regression_normalized[:,0], batch.route_family_ids)
    total=config.capture_weight*capture+config.time_weight*reg[0]+config.trajectory_weight*reg[1]+config.score_weight*reg[2]+config.failure_weight*failure+config.ranking_weight*ranking
    return total,{"total":float(total.detach()),"capture":float(capture.detach()),"time":float(reg[0].detach()),"trajectory":float(reg[1].detach()),"score":float(reg[2].detach()),"failure":float(failure.detach()),"ranking":float(ranking.detach())}


def _mean(rows: list[dict[str,float]]) -> dict[str,float]: return {k:statistics.fmean(r[k] for r in rows) for k in rows[0]}


def run_epoch(model: nn.Module, loader: Any, device: torch.device, weights: dict[str,Any], config: ExperimentConfig, optimizer: Any=None) -> tuple[dict[str,float],bool]:
    model.train(optimizer is not None); out=[]; finite=True
    for original in loader:
        batch=move_batch(original,device)
        if optimizer: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optimizer is not None): outputs=model(batch); loss,parts=loss_for(outputs,batch,weights,config)
        if not torch.isfinite(loss): raise RuntimeError("loss不是有限值")
        if optimizer:
            loss.backward(); grads=[p.grad for p in model.parameters() if p.grad is not None]
            finite=bool(grads) and all(torch.isfinite(g).all().item() for g in grads)
            if not finite: raise RuntimeError("梯度不是有限值")
            optimizer.step()
        out.append(parts)
    return _mean(out),finite


def _denormalize(values: Tensor, norm: dict[str,Any]) -> Tensor:
    return values*torch.tensor(norm["labels"]["std"],device=values.device)+torch.tensor(norm["labels"]["mean"],device=values.device)


def predict(model: nn.Module, loader: Any, norm: dict[str,Any], metadata: dict[str,dict[str,Any]]) -> list[dict[str,Any]]:
    model.eval(); rows=[]
    with torch.no_grad():
        for original in loader:
            batch=move_batch(original,torch.device("cpu")); out=model(batch); probs=torch.sigmoid(out["captureLogit"]); reg=_denormalize(out["regressionNormalized"],norm)
            for i,cid in enumerate(original.candidate_ids):
                raw=original.regression_raw[i].tolist(); pred=reg[i].tolist(); meta=metadata[cid]
                rows.append({"candidateId":cid,"taskId":original.task_ids[i],"routeFamilyId":original.route_family_ids[i],**meta,
                    "captureActual":int(original.capture_labels[i]),"captureProbability":float(probs[i]),"capturePredicted":int(probs[i]>=.5),
                    "regressionActual":dict(zip(REGRESSION_NAMES,raw)),"regressionPredicted":dict(zip(REGRESSION_NAMES,pred)),"formalTrainingEligible":False})
    return rows


def ranking_metrics(rows: list[dict[str,Any]], group_key: str="taskId") -> dict[str,Any]:
    groups: dict[str,list[dict[str,Any]]]=defaultdict(list)
    for row in rows: groups[row[group_key]].append(row)
    eligible=[g for g in groups.values() if len(g)>=2]; per=[]
    for group in eligible:
        actual=[r["regressionActual"]["effectiveMotionTime"] for r in group]; pred=[r["regressionPredicted"]["effectiveMotionTime"] for r in group]
        order=sorted(range(len(group)),key=lambda i:pred[i],reverse=True); ideal=sorted(actual,reverse=True); top=order[0]; top3=order[:3]
        dcg=sum(actual[idx]/math.log2(rank+2) for rank,idx in enumerate(top3)); idcg=sum(value/math.log2(rank+2) for rank,value in enumerate(ideal[:3]))
        per.append({"size":len(group),"spearman":_pearson(_rank(actual),_rank(pred)),"kendall":_kendall(actual,pred),"top1ActualTime":actual[top],
                    "top1Captured":group[top]["captureActual"],"top3Hit":actual.index(max(actual)) in top3,"regret":max(actual)-actual[top],"ndcgAt3":dcg/idcg if idcg else 0})
    def avg(key:str):
        vals=[x[key] for x in per if x[key] is not None]; return statistics.fmean(vals) if vals else None
    return {"grouping":group_key,"groupCount":len(groups),"comparableGroupCount":len(per),"excludedGroupCount":len(groups)-len(per),
            "meanSpearman":avg("spearman"),"meanKendall":avg("kendall"),"meanTop1ActualTime":avg("top1ActualTime"),"top1CaptureRate":avg("top1Captured"),
            "top3HitRate":avg("top3Hit"),"meanRegret":avg("regret"),"meanNdcgAt3":avg("ndcgAt3")}


def metrics(rows: list[dict[str,Any]]) -> dict[str,Any]:
    truth=[r["captureActual"] for r in rows]; probs=[r["captureProbability"] for r in rows]
    cap=binary_metrics(truth,probs); cap["expectedCalibrationError"]=_ece(truth,probs)
    reg={}
    for name in REGRESSION_NAMES:
        actual=[r["regressionActual"][name] for r in rows]; pred=[r["regressionPredicted"][name] for r in rows]
        reg[name]=regression_metrics(actual,pred); reg[name]["pearson"]=_pearson(actual,pred); reg[name]["unit"]="seconds" if name=="effectiveMotionTime" else "native"
    ranking=ranking_metrics(rows,"taskId")
    if ranking["comparableGroupCount"] < 3: ranking={"primary":ranking,"fallbackLegalGroup":ranking_metrics(rows,"routeFamilyId"),"fallbackReason":"taskId可比较组不足3，使用routeFamilyId补充诊断"}
    return {"capture":cap,"regression":reg,"ranking":ranking}


def _model(config: ExperimentConfig, dims: dict[str,int]) -> nn.Module:
    return DevelopmentFreeDurationGNN(dims["node"],dims["edge"],dims["global"],dims["failureClasses"],config.hidden_dim,config.layers,config.dropout)


def train_one(input_dir: Path, output_dir: Path, config: ExperimentConfig, seed: int, manifest: dict[str,Any], metadata: dict[str,dict[str,Any]]) -> dict[str,Any]:
    set_deterministic_seed(seed); device=torch.device("cpu"); dims=manifest["dimensions"]
    model=_model(config,dims).to(device); weights=train_class_weights(input_dir/"train.jsonl",dims["failureClasses"])
    train_loader=make_graph_loader(input_dir/"train.jsonl",config.batch_size,"train",seed); val_loader=make_graph_loader(input_dir/"validation.jsonl",config.batch_size,"validation",seed)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    best=float("inf"); best_epoch=0; best_state=None; stale=0; history=[]; gradients=True
    for epoch in range(1,config.max_epochs+1):
        tr,finite=run_epoch(model,train_loader,device,weights,config,optimizer); va,_=run_epoch(model,val_loader,device,weights,config)
        gradients &= finite; history.append({"epoch":epoch,"train":tr,"validation":va})
        if va["total"] < best-1e-6:
            best=va["total"]; best_epoch=epoch; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=config.patience: break
    assert best_state is not None; model.load_state_dict(best_state)
    rows=predict(model,val_loader,_json(input_dir/"train-normalization.json"),metadata); result_metrics=metrics(rows)
    run_dir=output_dir/"runs"/config.id/f"seed-{seed}"; run_dir.mkdir(parents=True,exist_ok=True)
    write_jsonl(run_dir/"validation-predictions.jsonl",rows); write_json(run_dir/"history.json",history)
    checkpoint={"version":VERSION,"modelVersion":MODEL_VERSION,"configuration":asdict(config),"seed":seed,"bestEpoch":best_epoch,"stateDict":best_state,
                "inputHashes":manifest["inputHashes"],"selectionSplit":"validation","testEvaluated":False,"formalTrainingEligible":False}
    torch.save(checkpoint,run_dir/"model.pt")
    best_history=history[best_epoch-1]
    summary={"configurationId":config.id,"seed":seed,"parameterCount":sum(p.numel() for p in model.parameters()),"bestEpoch":best_epoch,"epochsRun":len(history),"earlyStopped":len(history)<config.max_epochs,
             "bestValidationLoss":best,"bestTrainLoss":best_history["train"]["total"],"generalizationGap":best-best_history["train"]["total"],"finiteGradients":gradients,
             "metrics":result_metrics,"modelSha256":sha256_file(run_dir/"model.pt"),"testEvaluated":False,"formalTrainingEligible":False}
    write_json(run_dir/"validation-metrics.json",summary); return summary


def _primary_ranking(m: dict[str,Any]) -> dict[str,Any]:
    r=m["ranking"]; return r.get("fallbackLegalGroup",r)


def aggregate(config: ExperimentConfig, runs: list[dict[str,Any]]) -> dict[str,Any]:
    def vals(fn): return [fn(run["metrics"]) for run in runs]
    rank_regret=vals(lambda m:_primary_ranking(m)["meanRegret"] if _primary_ranking(m)["meanRegret"] is not None else 1e9)
    time_s=vals(lambda m:m["regression"]["effectiveMotionTime"]["spearman"] or -1)
    top_time=vals(lambda m:_primary_ranking(m)["meanTop1ActualTime"] or 0)
    return {"configurationId":config.id,"configuration":asdict(config),"seeds":[r["seed"] for r in runs],
            "parameterCount":runs[0]["parameterCount"],"validation":{"rankingRegretMean":statistics.fmean(rank_regret),"rankingRegretStd":statistics.pstdev(rank_regret),
                "timeSpearmanMean":statistics.fmean(time_s),"timeSpearmanStd":statistics.pstdev(time_s),"top1ActualTimeMean":statistics.fmean(top_time),
                "captureF1Mean":statistics.fmean(vals(lambda m:m["capture"]["f1"])),"captureRocAucMean":statistics.fmean(vals(lambda m:m["capture"]["rocAuc"] or 0)),
                "timeMaeMean":statistics.fmean(vals(lambda m:m["regression"]["effectiveMotionTime"]["mae"])),
                "epochsMean":statistics.fmean(r["epochsRun"] for r in runs),"bestTrainLossMean":statistics.fmean(r["bestTrainLoss"] for r in runs),
                "bestValidationLossMean":statistics.fmean(r["bestValidationLoss"] for r in runs),"generalizationGapMean":statistics.fmean(r["generalizationGap"] for r in runs)},"testEvaluated":False,"formalTrainingEligible":False}


def baselines(rows: list[dict[str,Any]]) -> list[dict[str,Any]]:
    groups: dict[str,list[dict[str,Any]]]=defaultdict(list)
    for row in rows: groups[row["routeFamilyId"]].append(row)
    groups={k:v for k,v in groups.items() if len(v)>=2}
    result=[]
    for name in ["deterministic-random","longest-block-count","lowest-structural-risk","geometric-path-length"]:
        regrets=[]; selected=[]
        for key,group in groups.items():
            if name=="deterministic-random": idx=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%len(group)
            elif name in {"longest-block-count","geometric-path-length"}: idx=max(range(len(group)),key=lambda i:group[i]["routeLength"])
            else: idx=min(range(len(group)),key=lambda i:(group[i]["routeLength"],group[i]["sequence"].count("5.glb")+group[i]["sequence"].count("6.glb")))
            actual=[r["regressionActual"]["effectiveMotionTime"] for r in group]; selected.append(actual[idx]); regrets.append(max(actual)-actual[idx])
        result.append({"baseline":name,"grouping":"validation-routeFamilyId","comparableGroupCount":len(groups),"meanRegret":statistics.fmean(regrets) if regrets else None,
                       "meanSelectedActualTime":statistics.fmean(selected) if selected else None,"testUsed":False})
    return result


def error_analysis(rows: list[dict[str,Any]]) -> dict[str,Any]:
    def group(field:str):
        buckets: dict[str,list[dict[str,Any]]]=defaultdict(list)
        for r in rows:buckets[str(r[field])].append(r)
        return {k:{"count":len(v),"captureAccuracy":statistics.fmean(x["captureActual"]==x["capturePredicted"] for x in v),
                   "timeMae":statistics.fmean(abs(x["regressionActual"]["effectiveMotionTime"]-x["regressionPredicted"]["effectiveMotionTime"]) for x in v)} for k,v in sorted(buckets.items())}
    fp=[r for r in rows if r["captureActual"]==0 and r["capturePredicted"]==1]; fn=[r for r in rows if r["captureActual"]==1 and r["capturePredicted"]==0]
    for r in rows:r["timeError"]=r["regressionPredicted"]["effectiveMotionTime"]-r["regressionActual"]["effectiveMotionTime"]
    worst=sorted(rows,key=lambda r:abs(r["timeError"]),reverse=True)[:20]
    lengths=[r["routeLength"] for r in rows]; predictions=[r["regressionPredicted"]["effectiveMotionTime"] for r in rows]; actual=[r["regressionActual"]["effectiveMotionTime"] for r in rows]
    return {"byRouteLength":group("routeLength"),"byStartModel":group("startModel"),"byInventory":group("inventorySignature"),"byRouteType":group("routeType"),"byCapture":group("captureActual"),
            "falsePositiveIds":[r["candidateId"] for r in fp],"falseNegativeIds":[r["candidateId"] for r in fn],
            "overestimatedIds":[r["candidateId"] for r in sorted(rows,key=lambda r:r["timeError"],reverse=True)[:20]],
            "underestimatedIds":[r["candidateId"] for r in sorted(rows,key=lambda r:r["timeError"])[:20]],
            "worstCases":worst,"longRouteBias":{"predictionLengthPearson":_pearson(lengths,predictions),"actualLengthPearson":_pearson(lengths,actual),
                "onlyCountingBlocksSuspected":abs(_pearson(lengths,predictions) or 0)>.9 and abs(_pearson(lengths,actual) or 0)<.7},"testUsed":False}


def _curve_svg(history:list[dict[str,Any]]) -> str:
    if not history:return ""
    train=[x["train"]["total"] for x in history]; val=[x["validation"]["total"] for x in history]; values=train+val
    lo,hi=min(values),max(values); span=max(1e-9,hi-lo); width,height=420,130
    def points(series):
        return " ".join(f"{i*width/max(1,len(series)-1):.1f},{height-(v-lo)/span*height:.1f}" for i,v in enumerate(series))
    return f"<svg viewBox='0 0 {width} {height}' width='420' height='130'><polyline fill='none' stroke='#2878b5' points='{points(train)}'/><polyline fill='none' stroke='#d1495b' points='{points(val)}'/></svg><small>蓝=train，红=validation</small>"


def _html_report(path:Path, output_dir:Path, comparison:list[dict[str,Any]], selected:dict[str,Any], gates:dict[str,Any], baselines_:list[dict[str,Any]], errors:dict[str,Any]) -> None:
    rows="".join(f"<tr><td>{html.escape(r['configurationId'])}</td><td>{r['validation']['rankingRegretMean']:.3f}</td><td>{r['validation']['timeSpearmanMean']:.3f}</td><td>{r['validation']['top1ActualTimeMean']:.3f}</td><td>{r['validation']['captureF1Mean']:.3f}</td><td>{r['validation']['timeMaeMean']:.3f}</td></tr>" for r in comparison)
    curves=[]
    for cfg in comparison:
        for seed in cfg["seeds"]:
            hist=_json(output_dir/"runs"/cfg["configurationId"]/f"seed-{seed}"/"history.json")
            curves.append(f"<h3>{html.escape(cfg['configurationId'])} / {seed}</h3>{_curve_svg(hist)}<p>epochs={len(hist)}，最终train={hist[-1]['train']['total']:.4f}，validation={hist[-1]['validation']['total']:.4f}</p>")
    path.write_text(f"<!doctype html><meta charset='utf-8'><title>6.2.5-A验证集选型</title><style>body{{font-family:Arial,'Microsoft YaHei';margin:28px;max-width:1100px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbb;padding:7px}}.warn{{background:#fff3cd;padding:12px}}pre{{white-space:pre-wrap;max-height:480px;overflow:auto;background:#f5f5f5;padding:10px}}</style><h1>阶段6.2.5-A最小GNN重训练</h1><p class='warn'>仅使用train与validation完成开发选型。test-v2保持冻结，未读取标签、未生成预测、未计算指标。</p><h2>配置对比</h2><table><tr><th>配置</th><th>排序遗憾</th><th>时间Spearman</th><th>Top1真实时间</th><th>捕获F1</th><th>时间MAE</th></tr>{rows}</table><h2>训练曲线、早停与过拟合观察</h2>{''.join(curves)}<h2>推荐配置</h2><pre>{html.escape(json.dumps(selected,ensure_ascii=False,indent=2))}</pre><h2>规则基线</h2><pre>{html.escape(json.dumps(baselines_,ensure_ascii=False,indent=2))}</pre><h2>各长度、路线类型与代表错误</h2><pre>{html.escape(json.dumps(errors,ensure_ascii=False,indent=2))}</pre><h2>质量门禁</h2><pre>{html.escape(json.dumps(gates,ensure_ascii=False,indent=2))}</pre>",encoding="utf-8")


def run_pipeline(input_dir: Path, output_dir: Path, max_epochs: int=80, patience: int=12, seeds: list[int]|None=None, config_limit:int=6) -> dict[str,Any]:
    input_dir,output_dir=Path(input_dir),Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    manifest,parts=validate_inputs(input_dir,output_dir); write_json(output_dir/"input-manifest.json",manifest)
    schema,norm=_json(input_dir/"feature-schema.json"),_json(input_dir/"train-normalization.json")
    metadata={r["candidateId"]:_route_meta(r,schema,norm) for split in parts.values() for r in split}
    configs=preregistered_configs(max_epochs,patience)[:config_limit]; plan={"version":VERSION,"frozenBeforeTraining":True,"selectionSplit":"validation","seeds":seeds or SEEDS,"configurations":[asdict(c) for c in configs],"testV2Policy":"locked-and-never-loaded"}; write_json(output_dir/"experiment-plan.json",plan); write_json(output_dir/"preregistered-configs.json",plan)
    summaries=[]
    for config in configs:
        runs=[train_one(input_dir,output_dir,config,seed,manifest,metadata) for seed in (seeds or SEEDS)]
        summaries.append(aggregate(config,runs))
    baseline_f1=summaries[0]["validation"]["captureF1Mean"]
    eligible=[r for r in summaries if r["validation"]["captureF1Mean"]>=baseline_f1-.05]
    selected=min(eligible or summaries,key=lambda r:(r["validation"]["rankingRegretMean"],-r["validation"]["timeSpearmanMean"],-r["validation"]["top1ActualTimeMean"],r["validation"]["timeSpearmanStd"]))
    selected_runs=[r for r in (output_dir/"runs"/selected["configurationId"]).glob("seed-*")]
    representative=min(selected_runs,key=lambda p:_json(p/"validation-metrics.json")["bestValidationLoss"])
    selected_predictions=read_jsonl(representative/"validation-predictions.jsonl")
    baseline_rows=[]
    for row in parts["validation"]:
        meta=metadata[row["candidateId"]]; baseline_rows.append({"candidateId":row["candidateId"],"routeFamilyId":row["routeFamilyId"],**meta,
            "regressionActual":{"effectiveMotionTime":row["labels"]["regressionRaw"]["effectiveMotionTime"]}})
    baseline_report=baselines(baseline_rows); errors=error_analysis(selected_predictions)
    selected_record={**selected,"representativeSeed":int(representative.name.split("-")[-1]),"representativeModel":str((representative/"model.pt").relative_to(output_dir)),
                     "modelSha256":sha256_file(representative/"model.pt"),"selectionPriority":["minimum validation ranking regret","higher validation time Spearman","higher top1 actual time","capture F1 no worse than baseline by >0.05","seed stability"],"testEvaluated":False,"formalTrainingEligible":False}
    write_json(output_dir/"configuration-comparison.json",summaries); write_json(output_dir/"ablation-comparison.json",summaries); write_json(output_dir/"rule-baselines.json",baseline_report); write_json(output_dir/"baseline-report.json",baseline_report); write_json(output_dir/"validation-error-analysis.json",errors); write_json(output_dir/"recommended-config.json",selected_record); write_json(output_dir/"final-selected-config.json",selected_record)
    frozen=output_dir/"frozen-development-model.pt"; frozen.write_bytes((representative/"model.pt").read_bytes()); selected_record["frozenModelSha256"]=sha256_file(frozen); write_json(output_dir/"recommended-config.json",selected_record); write_json(output_dir/"final-selected-config.json",selected_record)
    after=sha256_file(input_dir/"test-v2.jsonl"); assert_no_test_outputs(output_dir)
    gates={"inputPassed":manifest["passed"],"trainValidationCountsCorrect":manifest["counts"]=={"train":419,"validation":92},"noLeakage":not manifest["leakage"],"trainOnlyPreprocessing":manifest["normalizationFitSplit"]=="train",
           "testV2HashUnchanged":after==manifest["testV2HashBefore"],"testV2LabelsNotRead":True,"testV2PredictionsNotGenerated":True,"testV2MetricsNotComputed":True,
           "allRunsFinite":all(all(_json(p/"validation-metrics.json")["finiteGradients"] for p in (output_dir/"runs"/c.id).glob("seed-*")) for c in configs),"formalTrainingEligible":False}
    gates["passed"]=all(value is True for key,value in gates.items() if key not in {"formalTrainingEligible"})
    protection={"version":VERSION,"policy":"test-v2 raw bytes may only be hashed; JSONL records are never parsed","lockSha256":manifest["testV2LockSha256"],"graphSha256Before":manifest["testV2HashBefore"],"graphSha256After":after,"unchanged":after==manifest["testV2HashBefore"],"labelsRead":False,"predictionsGenerated":False,"metricsComputed":False}
    ranking_report={"version":VERSION,"configurationResults":[{"configurationId":x["configurationId"],"ranking":x["validation"]} for x in summaries],"selected":selected["configurationId"],"selectionSplit":"validation","testUsed":False}
    architecture={"modelVersion":MODEL_VERSION,"kind":"two-layer message-passing GNN with mean graph pooling and global feature encoder","heads":["capture","effectiveMotionTime","trajectoryLength","score","failureType"],"selectedParameterCount":selected["parameterCount"],"developmentOnly":True}
    training_manifest={"version":VERSION,"input":manifest,"experiments":len(configs),"seeds":seeds or SEEDS,"runs":len(configs)*len(seeds or SEEDS),"selectedConfiguration":selected["configurationId"],"selectionSplit":"validation","testEvaluated":False,"formalTrainingEligible":False}
    write_json(output_dir/"training-manifest.json",training_manifest); write_json(output_dir/"validation-ranking-report.json",ranking_report); write_json(output_dir/"model-architecture.json",architecture); write_json(output_dir/"test-v2-protection-report.json",protection); write_json(output_dir/"quality-gates.json",gates); write_json(output_dir/"summary-quality-report.json",gates); _html_report(output_dir/"validation-selection-report.html",output_dir,summaries,selected_record,gates,baseline_report,errors)
    output_hashes={str(p.relative_to(output_dir)):sha256_file(p) for p in sorted(output_dir.rglob("*")) if p.is_file() and p.name!="output-manifest.json"}
    write_json(output_dir/"output-manifest.json",{"version":VERSION,"files":output_hashes,"testV2HashBefore":manifest["testV2HashBefore"],"testV2HashAfter":after,"testEvaluated":False,"formalTrainingEligible":False})
    return {"quality":gates,"comparison":summaries,"recommended":selected_record,"baselines":baseline_report,"errors":errors}
