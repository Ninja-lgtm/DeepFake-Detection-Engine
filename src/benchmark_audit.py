import os
import glob
import time
import json
import random
import tracemalloc
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score,
    confusion_matrix
)

import sys
sys.path.insert(0, os.path.abspath('.'))

from src.model import DeepfakeDetector
from src.inference import InferencePipeline

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def run_audit():
    print("=" * 60)
    print("DEEPFAKE DETECTION ENGINE — COMPREHENSIVE BENCHMARK AUDIT")
    print("=" * 60)
    
    device = torch.device('cpu') # System hardware constraint
    audit_results = {}
    
    # -------------------------------------------------------------
    # PHASE 1: DATASET INVENTORY & INTEGRITY
    # -------------------------------------------------------------
    print("\n[PHASE 1] Inspecting Dataset Inventory & Integrity...")
    real_vids = sorted(glob.glob('data/train/real/*.mp4'))
    fake_vids = sorted(glob.glob('data/train/fake/*.mp4'))
    real_imgs = sorted(glob.glob('data/processed/real/*.jpg'))
    fake_imgs = sorted(glob.glob('data/processed/fake/*.jpg'))
    
    audit_results['dataset_inventory'] = {
        'num_real_videos': len(real_vids),
        'num_fake_videos': len(fake_vids),
        'total_videos': len(real_vids) + len(fake_vids),
        'num_real_images': len(real_imgs),
        'num_fake_images': len(fake_imgs),
        'total_images': len(real_imgs) + len(fake_imgs)
    }
    print(f"Videos: {len(real_vids)} Real, {len(fake_vids)} Fake (Total: {len(real_vids) + len(fake_vids)})")
    print(f"Images: {len(real_imgs)} Real, {len(fake_imgs)} Fake (Total: {len(real_imgs) + len(fake_imgs)})")

    # -------------------------------------------------------------
    # PHASE 2: LATENCY & EFFICIENCY PROFILING
    # -------------------------------------------------------------
    print("\n[PHASE 2] Profiling Computational Latency & Throughput...")
    pipeline = InferencePipeline(model_path='models/epoch_20.pth', device='cpu')
    
    # Measure MTCNN face detection latency on 20 sample frames
    sample_img_paths = real_imgs[:20]
    mtcnn_latencies = []
    for p in sample_img_paths:
        img_cv = cv2.imread(p)
        img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        t0 = time.perf_counter()
        _ = pipeline.preprocessor.mtcnn(pil_img)
        mtcnn_latencies.append(time.perf_counter() - t0)
    
    avg_mtcnn_latency_ms = float(np.mean(mtcnn_latencies) * 1000)
    print(f"MTCNN Face Detection per frame: {avg_mtcnn_latency_ms:.2f} ms")
    
    # Measure ResNet-18 + LSTM Model Inference Latency
    transform = get_transform()
    batch_tensor = torch.stack([transform(Image.open(p)) for p in sample_img_paths]).unsqueeze(1) # (20, 1, 3, 224, 224)
    
    # Warmup
    for _ in range(3):
        _ = pipeline.model(batch_tensor[:2])
        
    model_latencies = []
    tracemalloc.start()
    t_start = time.perf_counter()
    with torch.no_grad():
        for i in range(len(sample_img_paths)):
            t0 = time.perf_counter()
            _ = pipeline.model(batch_tensor[i:i+1])
            model_latencies.append(time.perf_counter() - t0)
    t_total = time.perf_counter() - t_start
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    avg_model_latency_ms = float(np.mean(model_latencies) * 1000)
    throughput_fps = float(len(sample_img_paths) / t_total)
    peak_mem_mb = float(peak_mem / (1024 * 1024))
    
    audit_results['efficiency'] = {
        'hardware': 'CPU (Intel/AMD x86_64, PyTorch 2.9.1+cpu)',
        'avg_mtcnn_ms_per_frame': avg_mtcnn_latency_ms,
        'avg_model_inference_ms_per_frame': avg_model_latency_ms,
        'total_ms_per_frame': avg_mtcnn_latency_ms + avg_model_latency_ms,
        'model_throughput_fps': throughput_fps,
        'peak_memory_traced_mb': peak_mem_mb
    }
    print(f"Model Inference per frame: {avg_model_latency_ms:.2f} ms (Throughput: {throughput_fps:.1f} FPS)")
    print(f"Combined latency per frame: {avg_mtcnn_latency_ms + avg_model_latency_ms:.2f} ms")
    print(f"Peak memory traced: {peak_mem_mb:.2f} MB")

    # -------------------------------------------------------------
    # PHASE 3: FRAME-LEVEL EVALUATION (STRATIFIED 1,000 SAMPLES)
    # -------------------------------------------------------------
    print("\n[PHASE 3] Running Frame-Level Evaluation (1,000 Stratified Samples)...")
    
    # Identify video IDs appearing in data/train
    train_real_ids = set([os.path.splitext(os.path.basename(f))[0] for f in real_vids])
    train_fake_ids = set([os.path.splitext(os.path.basename(f))[0] for f in fake_vids])
    
    # Split processed images into 'seen_video' (IDs matching data/train) vs 'unseen_video'
    seen_real_imgs = [p for p in real_imgs if os.path.basename(p).split('_frame')[0] in train_real_ids]
    unseen_real_imgs = [p for p in real_imgs if os.path.basename(p).split('_frame')[0] not in train_real_ids]
    
    seen_fake_imgs = [p for p in fake_imgs if os.path.basename(p).split('_frame')[0] in train_fake_ids]
    unseen_fake_imgs = [p for p in fake_imgs if os.path.basename(p).split('_frame')[0] not in train_fake_ids]
    
    print(f"Seen Video Frames: {len(seen_real_imgs)} Real, {len(seen_fake_imgs)} Fake")
    print(f"Unseen Video Frames: {len(unseen_real_imgs)} Real, {len(unseen_fake_imgs)} Fake")
    
    # Select 250 seen real, 250 seen fake, 250 unseen real, 250 unseen fake = 1000 balanced
    random.seed(SEED)
    eval_real_seen = random.sample(seen_real_imgs, 250)
    eval_fake_seen = random.sample(seen_fake_imgs, 250)
    eval_real_unseen = random.sample(unseen_real_imgs, 250)
    eval_fake_unseen = random.sample(unseen_fake_imgs, 250)
    
    eval_set = (
        [(p, 0.0, 'seen') for p in eval_real_seen] +
        [(p, 1.0, 'seen') for p in eval_fake_seen] +
        [(p, 0.0, 'unseen') for p in eval_real_unseen] +
        [(p, 1.0, 'unseen') for p in eval_fake_unseen]
    )
    random.shuffle(eval_set)
    
    y_true_all = np.array([item[1] for item in eval_set])
    subsets_all = [item[2] for item in eval_set]
    file_paths_all = [item[0] for item in eval_set]
    
    # Pre-load and transform images into memory
    print("Loading 1,000 evaluation images into tensors...")
    tensors_list = []
    for p, _, _ in eval_set:
        img = Image.open(p).convert('RGB')
        tensors_list.append(transform(img))
    eval_tensors = torch.stack(tensors_list).unsqueeze(1) # (1000, 1, 3, 224, 224)
    
    def evaluate_predictions(probs, y_true, threshold=0.5):
        y_pred = (probs >= threshold).astype(float)
        cm = confusion_matrix(y_true, y_pred, labels=[0.0, 1.0])
        tn, fp, fn, tp = cm.ravel()
        acc = accuracy_score(y_true, y_pred)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = f1_score(y_true, y_pred, zero_division=0)
        auc = roc_auc_score(y_true, probs)
        pr_auc = average_precision_score(y_true, probs)
        
        return {
            'threshold': float(threshold),
            'confusion_matrix': {'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp)},
            'accuracy': float(acc),
            'balanced_accuracy': float(bal_acc),
            'precision': float(prec),
            'recall': float(rec),
            'specificity': float(spec),
            'f1_score': float(f1),
            'roc_auc': float(auc),
            'pr_auc': float(pr_auc)
        }

    # Evaluate models
    checkpoints = {
        'epoch_20_deployed': 'models/epoch_20.pth',
        'epoch_10_peak': 'models/epoch_10.pth'
    }
    
    model_evals = {}
    
    for name, ckpt_path in checkpoints.items():
        print(f"\nEvaluating Checkpoint: {name} ({ckpt_path})...")
        m = DeepfakeDetector(num_layers=1)
        m.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
        m.eval()
        
        # Batch inference in chunks of 50
        all_probs = []
        with torch.no_grad():
            for idx in range(0, len(eval_tensors), 50):
                batch = eval_tensors[idx:idx+50]
                out = m(batch).squeeze(-1).squeeze(-1) # shape (B,)
                all_probs.extend(out.numpy().tolist())
                
        probs_np = np.array(all_probs)
        
        # Overall metrics
        metrics_05 = evaluate_predictions(probs_np, y_true_all, threshold=0.5)
        
        # Metrics on Seen vs Unseen subsets
        seen_mask = np.array([s == 'seen' for s in subsets_all])
        unseen_mask = ~seen_mask
        
        metrics_seen = evaluate_predictions(probs_np[seen_mask], y_true_all[seen_mask], threshold=0.5)
        metrics_unseen = evaluate_predictions(probs_np[unseen_mask], y_true_all[unseen_mask], threshold=0.5)
        
        # Threshold curve
        threshold_curve = []
        for th in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            threshold_curve.append(evaluate_predictions(probs_np, y_true_all, threshold=th))
            
        model_evals[name] = {
            'overall_threshold_0.5': metrics_05,
            'seen_videos_subset': metrics_seen,
            'unseen_videos_subset': metrics_unseen,
            'threshold_sweep': threshold_curve,
            'raw_predictions': probs_np.tolist()
        }
        
        print(f"[{name}] Overall: Acc={metrics_05['accuracy']*100:.2f}%, F1={metrics_05['f1_score']:.4f}, AUC={metrics_05['roc_auc']:.4f}")
        print(f"[{name}] Seen Videos:   Acc={metrics_seen['accuracy']*100:.2f}%, F1={metrics_seen['f1_score']:.4f}, AUC={metrics_seen['roc_auc']:.4f}")
        print(f"[{name}] Unseen Videos: Acc={metrics_unseen['accuracy']*100:.2f}%, F1={metrics_unseen['f1_score']:.4f}, AUC={metrics_unseen['roc_auc']:.4f}")

    # Baseline: Majority Class
    majority_pred = np.zeros_like(y_true_all)
    model_evals['majority_baseline'] = {
        'accuracy': float(accuracy_score(y_true_all, majority_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true_all, majority_pred)),
        'f1_score': float(f1_score(y_true_all, majority_pred, zero_division=0)),
        'roc_auc': 0.5
    }

    # -------------------------------------------------------------
    # PHASE 4: VIDEO-LEVEL END-TO-END PIPELINE BENCHMARK
    # -------------------------------------------------------------
    print("\n[PHASE 4] Running Video-Level Pipeline Benchmark on 20 Videos (10 Real, 10 Fake)...")
    eval_vids_real = real_vids[:10]
    eval_vids_fake = fake_vids[:10]
    
    vid_benchmark_v20 = []
    p20 = InferencePipeline(model_path='models/epoch_20.pth', device='cpu')
    
    for v in eval_vids_real:
        t0 = time.perf_counter()
        res = p20.process_video(v, threshold=0.5)
        dt = time.perf_counter() - t0
        vid_benchmark_v20.append({
            'video': os.path.basename(v),
            'ground_truth': 'real',
            'gt_label': 0.0,
            'pred_fake': res.get('video_is_fake', False),
            'confidence': res.get('overall_confidence', 0.0),
            'num_segments': len(res.get('manipulated_segments', [])),
            'latency_s': dt
        })
        
    for v in eval_vids_fake:
        t0 = time.perf_counter()
        res = p20.process_video(v, threshold=0.5)
        dt = time.perf_counter() - t0
        vid_benchmark_v20.append({
            'video': os.path.basename(v),
            'ground_truth': 'fake',
            'gt_label': 1.0,
            'pred_fake': res.get('video_is_fake', False),
            'confidence': res.get('overall_confidence', 0.0),
            'num_segments': len(res.get('manipulated_segments', [])),
            'latency_s': dt
        })
        
    v20_gt = [x['gt_label'] for x in vid_benchmark_v20]
    v20_pred = [1.0 if x['pred_fake'] else 0.0 for x in vid_benchmark_v20]
    v20_conf = [x['confidence'] for x in vid_benchmark_v20]
    
    video_metrics_v20 = {
        'accuracy': float(accuracy_score(v20_gt, v20_pred)),
        'f1': float(f1_score(v20_gt, v20_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(v20_gt, v20_conf)),
        'confusion_matrix': confusion_matrix(v20_gt, v20_pred).tolist(),
        'avg_video_latency_s': float(np.mean([x['latency_s'] for x in vid_benchmark_v20])),
        'items': vid_benchmark_v20
    }
    print(f"Video Pipeline (Epoch 20): Acc={video_metrics_v20['accuracy']*100:.1f}%, F1={video_metrics_v20['f1']:.4f}, AUC={video_metrics_v20['roc_auc']:.4f}")

    # -------------------------------------------------------------
    # PHASE 5: ERROR ANALYSIS
    # -------------------------------------------------------------
    print("\n[PHASE 5] Performing Error Analysis...")
    ep20_probs = np.array(model_evals['epoch_20_deployed']['raw_predictions'])
    ep10_probs = np.array(model_evals['epoch_10_peak']['raw_predictions'])
    
    # For epoch 20
    ep20_fps = [] # False Positives: ground truth 0, highest prob
    ep20_fns = [] # False Negatives: ground truth 1, lowest prob
    
    for i in range(len(eval_set)):
        path, label, subset = eval_set[i]
        prob = ep20_probs[i]
        if label == 0.0 and prob >= 0.5:
            ep20_fps.append({'path': os.path.basename(path), 'prob': float(prob), 'subset': subset})
        elif label == 1.0 and prob < 0.5:
            ep20_fns.append({'path': os.path.basename(path), 'prob': float(prob), 'subset': subset})
            
    ep20_fps.sort(key=lambda x: x['prob'], reverse=True)
    ep20_fns.sort(key=lambda x: x['prob'])
    
    error_analysis = {
        'epoch_20_fp_count': len(ep20_fps),
        'epoch_20_fn_count': len(ep20_fns),
        'top_5_false_positives_epoch_20': ep20_fps[:5],
        'top_5_false_negatives_epoch_20': ep20_fns[:5]
    }
    print(f"Epoch 20 Errors on 1000 frames: {len(ep20_fps)} False Positives, {len(ep20_fns)} False Negatives")
    
    # Remove raw predictions array from json to keep file clean
    del model_evals['epoch_20_deployed']['raw_predictions']
    del model_evals['epoch_10_peak']['raw_predictions']
    
    audit_results['model_evaluations'] = model_evals
    audit_results['video_evaluation'] = video_metrics_v20
    audit_results['error_analysis'] = error_analysis
    
    # Save full audit output to json
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/benchmark_audit_results.json', 'w') as f:
        json.dump(audit_results, f, indent=2)
    print("\n✅ Benchmark Audit Complete! Results saved to outputs/benchmark_audit_results.json")

if __name__ == '__main__':
    run_audit()
