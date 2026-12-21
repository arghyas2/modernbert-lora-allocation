"""Resolve immutable revisions, persist stratified indices, and cache tokenization."""
import argparse
import os
import numpy as np
from datasets import DatasetDict, load_dataset
from huggingface_hub import HfApi
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from .common import DATA, MODEL, DATASET, digest, read, write

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-revision', default='main')
    p.add_argument('--dataset-revision', default='main')
    args = p.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if (DATA / 'manifest.json').exists():
        m = read(DATA / 'manifest.json')
        assert m['requested_revisions'] == [args.model_revision, args.dataset_revision], 'Use a different PROJECT_DATA for different revisions'
        assert (DATA / 'tokenized/dataset_dict.json').exists()
        indices = np.load(DATA / 'split_indices.npz')
        assert digest({k: indices[k].tolist() for k in indices.files}) == m['split_digest'], 'Saved split indices changed'
        print('Reusing prepared data:', DATA)
        return
    api = HfApi()
    revisions = DATA / 'revisions.json'
    if revisions.exists():
        rev = read(revisions)
        assert rev['requested_revisions'] == [args.model_revision, args.dataset_revision]
    else:
        rev = dict(model_revision=api.model_info(MODEL, revision=args.model_revision).sha,
                   dataset_revision=api.dataset_info(DATASET, revision=args.dataset_revision).sha,
                   requested_revisions=[args.model_revision, args.dataset_revision])
        write(revisions, rev)
    raw = load_dataset(DATASET, revision=rev['dataset_revision'])
    assert len(raw['train']) == 120000 and len(raw['test']) == 7600
    index_path = DATA / 'split_indices.npz'
    if not index_path.exists():
        train, val = train_test_split(np.arange(120000), test_size=12000, random_state=1729, stratify=raw['train']['label'])
        np.savez(index_path, train=train, validation=val)
    indices = np.load(index_path)
    assert len(indices['train']) == 108000 and len(indices['validation']) == 12000
    assert len(set(indices['train']) | set(indices['validation'])) == 120000
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=rev['model_revision'])
    tokenizer.save_pretrained(DATA / 'tokenizer')
    def encode(batch, ids):
        full = tokenizer(batch['text'], truncation=False, verbose=False)['input_ids']
        token = tokenizer(batch['text'], truncation=True, max_length=256)
        token.update(example_id=ids, token_length=[len(x) for x in full], labels=batch['label'])
        return token
    tokenized = {}
    for split in ('train', 'test'):
        tokenized[split] = raw[split].map(encode, with_indices=True, batched=True, remove_columns=raw[split].column_names)
    prepared = DatasetDict(train=tokenized['train'].select(indices['train']), validation=tokenized['train'].select(indices['validation']), test=tokenized['test'])
    prepared.save_to_disk(DATA / 'tokenized')
    manifest = dict(**rev, model=MODEL, dataset=DATASET, max_length=256, split_seed=1729,
                    split_digest=digest({k: indices[k].tolist() for k in indices.files}),
                    classes=raw['train'].features['label'].names,
                    sizes={k: len(v) for k,v in prepared.items()},
                    truncation_frequency={k: float(np.mean(np.array(v['token_length']) > 256)) for k,v in prepared.items()})
    write(DATA / 'manifest.json', manifest)
    print('Prepared data:', DATA)

if __name__ == '__main__':
    main()
