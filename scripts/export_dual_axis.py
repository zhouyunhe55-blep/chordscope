"""Export every seed and duration-weighted comparison, never promote a winner."""
from collections import defaultdict
import importlib.metadata
import json
import numpy as np
import torch
from training.robustness.dual_axis import OUT,DATA,METHODS,SEEDS,ExtensionEvidence
from training.robustness.dual_axis_run import read
from training.robustness.native import ROOT
from training.robustness.next_data import save,sha


def stats(values):
    return dict(mean=float(np.mean(values)),std=float(np.std(values)),minimum=float(min(values)),maximum=float(max(values)))


def main():
    target=ROOT/'model_artifacts/dual-axis-v1';target.mkdir(parents=True,exist_ok=True)
    report=read(OUT/'test-results.json');complete=read(OUT/'models/complete.json')
    assert sha(OUT/'models/complete.json')==report['checkpoint_manifest_sha256']
    assert sha(OUT/'training-protocol.json')==complete['protocol_sha256']
    assert sha(DATA/'manifest.json')==read(OUT/'training-protocol.json')['manifest_sha256']
    for run in complete['runs']:
        path=OUT/'models'/run['checkpoint'];assert sha(path)==run['sha256']
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert all(torch.isfinite(v).all() for v in state['state'].values())
        model=ExtensionEvidence();model.load_state_dict(state['state'],strict=True)
    summaries={};deltas={}
    for condition in ['clean','overdrive','unseen_hardclip']:
        baseline=report['strict_real'][condition+' / C0'];summaries[condition]={'C0':baseline};deltas[condition]={}
        for method in METHODS:
            summaries[condition][method]={};deltas[condition][method]={}
            for metric in ['root','majmin','sevenths','full_structure']:
                values=[report['strict_real'][condition+' / '+method+'_'+str(s)][metric]['accuracy'] for s in SEEDS]
                summaries[condition][method][metric]=stats(values)
                deltas[condition][method][metric]=stats([100*(v-baseline[metric]['accuracy']) for v in values])
    subset={}
    for condition in ['clean','overdrive','unseen_hardclip','paired_clean','paired_changed']:
        subset[condition]={'C0':report['summary'][condition+' / C0']}
        for method in METHODS:
            subset[condition][method]={}
            for metric in ['compatible_accuracy','complex_accuracy','simple_accuracy','triad_downgrade_rate','simple_false_extension_rate']:
                subset[condition][method][metric]=stats([report['summary'][condition+' / '+method+'_'+str(s)][metric] for s in SEEDS])
    pair={}
    for method in METHODS:
        pair[method]={metric:stats([report['pair_diagnostics'][method+'_'+str(s)][metric] for s in SEEDS]) for metric in ['both_correct_rate','timbre_agreement_rate']}
    pair['C0']=report['pair_diagnostics']['C0']
    report_summary=dict(real=summaries,real_gain_pp=deltas,subsets=subset,pair_diagnostics=pair,
        selected_epochs=[{k:r[k] for k in ['method','seed','best_epoch']} for r in complete['runs']],
        production_promoted=False,not_a_SheetSage2_finetune=True,
        interpretation='single-fold duration-weighted development regression, not overall website accuracy or a new live benchmark')
    save(OUT/'summary.json',report_summary)
    for name in ['data-protocol.json','data-audit.json','preparation.json','training-protocol.json','summary.json']:
        save(target/name,read(OUT/name))
    save(target/'test-results.json',report);save(target/'checkpoints.json',complete)
    save(target/'environment.json',{name:importlib.metadata.version(name) for name in ['torch','numpy','scipy','librosa','tinysoundfont','mir_eval']})
    save(target/'provenance.json',dict(source_code='training/robustness/dual_axis.py and dual_axis_run.py',
        all_seeds_exported=True,total_optimizer_steps=complete['total_optimizer_steps'],
        weight_files_exported=False,audio_exported=False,source_arrays_exported=False,
        report_sha256=sha(OUT/'test-results.json'),native_decoder_sha256=sha(ROOT/'vendor/ChordFormer/data/full_chord_list.txt')))
    (target/'.gitattributes').write_text('*.json -text whitespace=cr-at-eol\n',encoding='utf-8')
    print(json.dumps(dict(real_gain_pp=deltas,pair_diagnostics=pair),indent=2))


if __name__=='__main__':main()
