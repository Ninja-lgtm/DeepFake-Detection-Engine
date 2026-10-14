import os
import glob
import json
import random
import pandas as pd
from collections import defaultdict

SEED = 42
random.seed(SEED)

def build_manifests():
    print("Building strict identity-disjoint, leakage-free dataset split manifests...")
    
    real_imgs = sorted(glob.glob('data/processed/real/*.jpg'))
    fake_imgs = sorted(glob.glob('data/processed/fake/*.jpg'))
    real_vids = sorted(glob.glob('data/train/real/*.mp4'))
    fake_vids = sorted(glob.glob('data/train/fake/*.mp4'))
    
    # 1. Map identities and construct disjoint components
    adj = defaultdict(set)
    for f in fake_imgs:
        src = os.path.basename(f).split('_frame')[0]
        parts = src.split('_')
        if len(parts) >= 2:
            adj[parts[0]].add(parts[1])
            adj[parts[1]].add(parts[0])

    for f in fake_vids:
        src = os.path.splitext(os.path.basename(f))[0]
        parts = src.split('_')
        if len(parts) >= 2:
            adj[parts[0]].add(parts[1])
            adj[parts[1]].add(parts[0])

    visited = set()
    components = []
    all_nodes = sorted(list(adj.keys()))

    for node in all_nodes:
        if node not in visited:
            comp = []
            q = [node]
            visited.add(node)
            while q:
                curr = q.pop(0)
                comp.append(curr)
                for neighbor in adj[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        q.append(neighbor)
            components.append(sorted(comp))

    all_real_ids = set([os.path.basename(f).split('_frame')[0] for f in real_imgs])
    all_real_ids.update([os.path.splitext(os.path.basename(f))[0] for f in real_vids])

    unpaired_real = [r for r in sorted(list(all_real_ids)) if r not in visited]
    for r in unpaired_real:
        components.append([r])

    print(f"Identified {len(components)} independent identity clusters.")

    # 2. Partition components 70% Train, 15% Val, 15% Test
    comp_indices = list(range(len(components)))
    random.shuffle(comp_indices)

    n_total = len(components)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)

    train_comps = set([comp_indices[i] for i in range(n_train)])
    val_comps = set([comp_indices[i] for i in range(n_train, n_train + n_val)])
    test_comps = set([comp_indices[i] for i in range(n_train + n_val, n_total)])

    id_to_split = {}
    id_to_comp_id = {}
    for i, comp in enumerate(components):
        sp = 'train' if i in train_comps else ('val' if i in val_comps else 'test')
        cid = f"comp_{i:03d}"
        for ident in comp:
            id_to_split[ident] = sp
            id_to_comp_id[ident] = cid

    # 3. Build unified record list
    records = []
    
    # Processed Images
    for p in real_imgs:
        fname = os.path.basename(p)
        vid_id = fname.split('_frame')[0]
        frame_idx = int(fname.split('_frame')[1].replace('.jpg', ''))
        sp = id_to_split.get(vid_id, 'train')
        cid = id_to_comp_id.get(vid_id, 'comp_unknown')
        records.append({
            'sample_id': f"img_real_{fname}",
            'file_path': p.replace('\\', '/'),
            'sample_type': 'image',
            'label': 0.0,
            'label_name': 'real',
            'source_video_id': vid_id,
            'primary_identity': vid_id,
            'secondary_identity': None,
            'component_id': cid,
            'frame_index': frame_idx,
            'split': sp
        })

    for p in fake_imgs:
        fname = os.path.basename(p)
        if '_frame' in fname:
            vid_id = fname.split('_frame')[0]
            try:
                frame_idx = int(fname.split('_frame')[1].replace('.jpg', ''))
            except:
                frame_idx = 0
            parts = vid_id.split('_')
            p_id = parts[0]
            s_id = parts[1] if len(parts) > 1 else None
            sp = id_to_split.get(p_id, 'train')
            cid = id_to_comp_id.get(p_id, 'comp_unknown')
            stype = 'image'
        else:
            # User uploaded test images during app execution
            vid_id = 'user_upload'
            frame_idx = 0
            p_id = 'user_upload'
            s_id = None
            sp = 'exclude' # Do not include in training or benchmark splits
            cid = 'comp_user_upload'
            stype = 'user_upload'

        records.append({
            'sample_id': f"img_fake_{fname}",
            'file_path': p.replace('\\', '/'),
            'sample_type': stype,
            'label': 1.0,
            'label_name': 'fake',
            'source_video_id': vid_id,
            'primary_identity': p_id,
            'secondary_identity': s_id,
            'component_id': cid,
            'frame_index': frame_idx,
            'split': sp
        })

    # Raw Videos
    for p in real_vids:
        fname = os.path.basename(p)
        vid_id = os.path.splitext(fname)[0]
        sp = id_to_split.get(vid_id, 'train')
        cid = id_to_comp_id.get(vid_id, 'comp_unknown')
        records.append({
            'sample_id': f"vid_real_{fname}",
            'file_path': p.replace('\\', '/'),
            'sample_type': 'video',
            'label': 0.0,
            'label_name': 'real',
            'source_video_id': vid_id,
            'primary_identity': vid_id,
            'secondary_identity': None,
            'component_id': cid,
            'frame_index': None,
            'split': sp
        })

    for p in fake_vids:
        fname = os.path.basename(p)
        vid_id = os.path.splitext(fname)[0]
        parts = vid_id.split('_')
        p_id = parts[0]
        s_id = parts[1] if len(parts) > 1 else None
        sp = id_to_split.get(p_id, 'train')
        cid = id_to_comp_id.get(p_id, 'comp_unknown')
        records.append({
            'sample_id': f"vid_fake_{fname}",
            'file_path': p.replace('\\', '/'),
            'sample_type': 'video',
            'label': 1.0,
            'label_name': 'fake',
            'source_video_id': vid_id,
            'primary_identity': p_id,
            'secondary_identity': s_id,
            'component_id': cid,
            'frame_index': None,
            'split': sp
        })

    df = pd.DataFrame(records)
    
    # Save manifests
    os.makedirs('data/splits', exist_ok=True)
    df.to_csv('data/manifest_all_samples.csv', index=False)
    
    train_df = df[df['split'] == 'train']
    val_df = df[df['split'] == 'val']
    test_df = df[df['split'] == 'test']
    
    train_df.to_csv('data/splits/train_manifest.csv', index=False)
    val_df.to_csv('data/splits/val_manifest.csv', index=False)
    test_df.to_csv('data/splits/test_manifest.csv', index=False)
    
    # Leakage verification assertion
    train_ids = set(train_df['primary_identity']).union(set(train_df['secondary_identity'].dropna()))
    val_ids = set(val_df['primary_identity']).union(set(val_df['secondary_identity'].dropna()))
    test_ids = set(test_df['primary_identity']).union(set(test_df['secondary_identity'].dropna()))
    
    leak_train_val = train_ids.intersection(val_ids)
    leak_train_test = train_ids.intersection(test_ids)
    leak_val_test = val_ids.intersection(test_ids)
    
    print("\n--- LEAKAGE VERIFICATION ---")
    print(f"Train/Val Identity Overlap: {len(leak_train_val)} (Expected: 0)")
    print(f"Train/Test Identity Overlap: {len(leak_train_test)} (Expected: 0)")
    print(f"Val/Test Identity Overlap: {len(leak_val_test)} (Expected: 0)")
    assert len(leak_train_val) == 0, "Train-Val Leakage detected!"
    assert len(leak_train_test) == 0, "Train-Test Leakage detected!"
    assert len(leak_val_test) == 0, "Val-Test Leakage detected!"
    print("[PASSED] MATHEMATICAL PROOF: 100% Identity-Disjoint and Leakage-Free!")

    summary = {
        'total_records': len(df),
        'num_components': len(components),
        'splits': {
            'train': {
                'total_samples': len(train_df),
                'images': {
                    'real': int(((train_df['sample_type'] == 'image') & (train_df['label'] == 0)).sum()),
                    'fake': int(((train_df['sample_type'] == 'image') & (train_df['label'] == 1)).sum()),
                },
                'videos': {
                    'real': int(((train_df['sample_type'] == 'video') & (train_df['label'] == 0)).sum()),
                    'fake': int(((train_df['sample_type'] == 'video') & (train_df['label'] == 1)).sum()),
                },
                'unique_identities': len(train_ids)
            },
            'val': {
                'total_samples': len(val_df),
                'images': {
                    'real': int(((val_df['sample_type'] == 'image') & (val_df['label'] == 0)).sum()),
                    'fake': int(((val_df['sample_type'] == 'image') & (val_df['label'] == 1)).sum()),
                },
                'videos': {
                    'real': int(((val_df['sample_type'] == 'video') & (val_df['label'] == 0)).sum()),
                    'fake': int(((val_df['sample_type'] == 'video') & (val_df['label'] == 1)).sum()),
                },
                'unique_identities': len(val_ids)
            },
            'test': {
                'total_samples': len(test_df),
                'images': {
                    'real': int(((test_df['sample_type'] == 'image') & (test_df['label'] == 0)).sum()),
                    'fake': int(((test_df['sample_type'] == 'image') & (test_df['label'] == 1)).sum()),
                },
                'videos': {
                    'real': int(((test_df['sample_type'] == 'video') & (test_df['label'] == 0)).sum()),
                    'fake': int(((test_df['sample_type'] == 'video') & (test_df['label'] == 1)).sum()),
                },
                'unique_identities': len(test_ids)
            }
        }
    }

    with open('data/splits/split_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\nSaved:")
    print(" - data/manifest_all_samples.csv")
    print(" - data/splits/train_manifest.csv")
    print(" - data/splits/val_manifest.csv")
    print(" - data/splits/test_manifest.csv")
    print(" - data/splits/split_summary.json")

if __name__ == '__main__':
    build_manifests()
