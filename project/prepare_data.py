"""Prepare one shared AG News split for the entire study (report §3.3).

Run before pilot or train. Using the paths and identifiers in common, this
command resolves Hub revisions, saves the tokenizer and split indices, and
writes tokenized datasets plus a manifest. runtime.loader pads the stored
sequences later. train fits weights on training rows and selects checkpoints
on validation rows. evaluate scores the official test rows only after the
inventory is locked. Preprocessing all three splits does no model selection.
"""
import argparse
import os
import numpy as np
from datasets import DatasetDict, load_dataset
from huggingface_hub import HfApi
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from .common import DATA, MODEL, DATASET, digest, read, write

def main():
    """Prepare or reuse the data directory requested by the command line.

    The optional model and dataset revisions default to main. First use
    can download the dataset and tokenizer. Reuse checks the revision
    requests, dataset descriptor and split digest before returning. A
    different revision request needs its own data directory.
    """
    p = argparse.ArgumentParser()
    p.add_argument('--model-revision', default='main')
    p.add_argument('--dataset-revision', default='main')
    args = p.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    # A saved manifest marks completed preparation. Checking the ordered
    # ID lists detects changes in membership or order across experiments.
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
    # A branch such as main may move. Save resolved commits before the
    # expensive work so an interrupted preparation can reuse the same inputs.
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
        # Stratification preserves the label proportions of the official
        # 120,000 training rows. Each of World, Sports, Business and
        # Sci/Tech contributes 27,000 fit rows and 3,000 validation rows.
        # 1729 is a fixed split seed, separate from training seeds 42–44.
        # The report gives no special mathematical significance to its value.
        train, val = train_test_split(np.arange(120000), test_size=12000, random_state=1729, stratify=raw['train']['label'])
        np.savez(index_path, train=train, validation=val)
    indices = np.load(index_path)
    assert len(indices['train']) == 108000 and len(indices['validation']) == 12000
    # The two lengths sum to 120,000. A union of the same size rules
    # out duplicate IDs both within and across the selected subsets.
    assert len(set(indices['train']) | set(indices['validation'])) == 120000
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=rev['model_revision'])
    tokenizer.save_pretrained(DATA / 'tokenizer')
    def encode(batch, ids):
        """Tokenize a batch and keep its original article IDs and lengths.

        Args:
            batch: Mapping of column names to lists of article texts and labels.
            ids: Row indices in the original official split, supplied by map.

        Returns:
            Batched token IDs, attention masks, class IDs, original indices
            and full token counts. Each unpadded sequence has at most 256
            tokens after truncation, including the tokenizer's special tokens.
        """
        # Subword tokens can split one word into several IDs. Counting
        # before truncation lets analyze distinguish long articles from
        # articles that happened to end exactly at the 256-token limit.
        full = tokenizer(batch['text'], truncation=False, verbose=False)['input_ids']
        # Use the pinned vocabulary that the encoder's embedding table
        # expects. Leave sequences ragged until runtime knows the batch.
        token = tokenizer(batch['text'], truncation=True, max_length=256)
        token.update(example_id=ids, token_length=[len(x) for x in full], labels=batch['label'])
        return token
    tokenized = {}
    for split in ('train', 'test'):
        tokenized[split] = raw[split].map(encode, with_indices=True, batched=True, remove_columns=raw[split].column_names)
    # Select after assigning IDs, so validation mistakes still point to
    # the source training rows. The 7,600 official test rows retain their
    # own index space and all 1,900 examples per class.
    prepared = DatasetDict(train=tokenized['train'].select(indices['train']), validation=tokenized['train'].select(indices['validation']), test=tokenized['test'])
    prepared.save_to_disk(DATA / 'tokenized')
    # A Boolean mean is the fraction above the limit (True counts as 1).
    # The archived fractions correspond to 32 train, 5 validation and
    # 0 test articles truncated. No articles are dropped by truncation.
    manifest = dict(**rev, model=MODEL, dataset=DATASET, max_length=256, split_seed=1729,
                    split_digest=digest({k: indices[k].tolist() for k in indices.files}),
                    classes=raw['train'].features['label'].names,
                    sizes={k: len(v) for k,v in prepared.items()},
                    truncation_frequency={k: float(np.mean(np.array(v['token_length']) > 256)) for k,v in prepared.items()})
    write(DATA / 'manifest.json', manifest)
    print('Prepared data:', DATA)

if __name__ == '__main__':
    main()
