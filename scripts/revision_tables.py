from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get('IOTJ_REVISION_DATA', str(ROOT / 'assets/published/revision')))
TEX_DIR = ROOT / 'results/tables'


def load_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def tex_num(v: float, nd: int = 1, signed: bool = True) -> str:
    r = round(v, nd)
    if abs(r) < 1e-12:
        return f'{0.0:.{nd}f}'
    if signed:
        if r > 0:
            return f'+{r:.{nd}f}'
        return f'$-${abs(r):.{nd}f}'
    if r < 0:
        return f'$-${abs(r):.{nd}f}'
    return f'{r:.{nd}f}'


def tex_ci(arr: list[float], nd: int = 1, signed: bool = True) -> str:
    m, lo, hi = arr
    return f'{tex_num(m, nd, signed)} [{tex_num(lo, nd, signed)}, {tex_num(hi, nd, signed)}]'


def tex_ci_bracket(lo: float, hi: float, nd: int = 1, signed: bool = True) -> str:
    return f'[{tex_num(lo, nd, signed)}, {tex_num(hi, nd, signed)}]'


def main() -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    s = load_json(SOURCE / 'summary.json')
    w = load_json(SOURCE / 'wrist_summary.json')
    r23 = load_json(SOURCE / 'r23_results.json')
    ex = load_json(SOURCE / 'existing_results.json')
    ala = load_json(SOURCE / 'fedala_r23_results.json')
    fwd = load_json(SOURCE / 'strict_forward_summary.json')
    sig_main, sig_ala, sig_fwd = s['fingerprint'], ala['fingerprint'], fwd['fingerprint']
    assert sig_main == s['fingerprint'] == w['fingerprint'] == r23['fingerprint'] == ex['fingerprint']
    assert sig_ala == ala['fingerprint']
    assert sig_fwd == fwd['fingerprint']

    a_sel = w['arms']['ffl_A_selected']
    b_sel = w['arms']['ffl_B_selected']
    b_fix = w['arms']['ffl_B_fixed']
    c_sel = w['arms']['ffl_C_selected']
    c_fix = w['arms']['ffl_C_fixed']
    cov = ex['coverage']
    tq = dict(zip(cov['percentile_keys'], cov['test_coverage_pct_quantiles']))
    trq = dict(zip(cov['percentile_keys'], cov['train_coverage_pct_quantiles']))
    dist = s['r26_all_distributions']

    switching = load_json(SOURCE / 'wrist_switching.json')
    dev_lower_pct = switching['dev_lower_pct']
    harm = switching['harm']
    sleep_recall = switching['sleep_recall']

    # 1. generated_revision_macros.tex
    macros = [
        '% Generated numerical macros. Do not edit by hand.',
        f'% Main verification fingerprint: {sig_main}',
        f'% FedALA verification fingerprint: {sig_ala}',
        # PAAWS ffl in-fold dev-selected (A_selected)
        f'\\newcommand{{\\paDevLeftS}}{{{tex_num(a_sel["left"]["S"]["mean"], 1, False)}}}',
        f'\\newcommand{{\\paDevLeftP}}{{{tex_num(a_sel["left"]["P"]["mean"], 1, False)}}}',
        f'\\newcommand{{\\paDevRightS}}{{{tex_num(a_sel["right"]["S"]["mean"], 1, False)}}}',
        f'\\newcommand{{\\paDevRightP}}{{{tex_num(a_sel["right"]["P"]["mean"], 1, False)}}}',
        f'\\newcommand{{\\paDevLeftLowerPct}}{{{dev_lower_pct["left"]:.1f}}}',
        f'\\newcommand{{\\paDevRightLowerPct}}{{{dev_lower_pct["right"]:.1f}}}',
        f'\\newcommand{{\\paDevMirRawG}}{{{tex_num(a_sel["right"]["G"]["mean"], 1, False)}}}',
        f'\\newcommand{{\\paDevMirS}}{{{tex_num(a_sel["mirror"]["S"]["mean"], 1, False)}}}',
        f'\\newcommand{{\\paDevMirG}}{{{tex_num(a_sel["mirror"]["G"]["mean"], 1, False)}}}',
        f'\\newcommand{{\\paDevMirP}}{{{tex_num(a_sel["mirror"]["P"]["mean"], 1, False)}}}',
        f'\\newcommand{{\\paDevMirPminusRawG}}{{{tex_ci(a_sel["mirror_P_minus_raw_G"]["seed_20261202"], 1, True)}}}',
        f'\\newcommand{{\\paDevMirPG}}{{{tex_ci(a_sel["mirror_P_minus_mirror_G"]["seed_20261202"], 1, True)}}}',
        f'\\newcommand{{\\paDevBefore}}{{{tex_num(a_sel["left"]["gain"]["mean"], 1, True)}}}',
        f'\\newcommand{{\\paDevBeforeCI}}{{{tex_ci(a_sel["left"]["gain"]["seed_20261202"], 1, True)}}}',
        f'\\newcommand{{\\paDevAfter}}{{{tex_num(a_sel["right"]["gain"]["mean"], 1, True)}}}',
        f'\\newcommand{{\\paDevAfterCI}}{{{tex_ci(a_sel["right"]["gain"]["seed_20261202"], 1, True)}}}',
        f'\\newcommand{{\\paDevDrop}}{{{tex_num(a_sel["raw_drop"]["mean"], 1, False)}}}',
        f'\\newcommand{{\\paDevDropCI}}{{{tex_ci(a_sel["raw_drop"]["seed_20261202"], 1, False)}}}',
        f'\\newcommand{{\\paDevMirGain}}{{{tex_num(a_sel["mirror"]["gain"]["mean"], 1, True)}}}',
        f'\\newcommand{{\\paDevMirGainCI}}{{{tex_ci(a_sel["mirror"]["gain"]["seed_20261202"], 1, True)}}}',
        f'\\newcommand{{\\paDevMirDrop}}{{{tex_num(a_sel["mirror_drop"]["mean"], 2, False)}}}',
        f'\\newcommand{{\\paDevMirDropOne}}{{{tex_num(a_sel["mirror_drop"]["mean"], 1, False)}}}',
        f'\\newcommand{{\\paDevMirDropCI}}{{{tex_ci(a_sel["mirror_drop"]["seed_20261202"], 2, False)}}}',
        f'\\newcommand{{\\paDevMirDropCIOne}}{{{tex_ci(a_sel["mirror_drop"]["seed_20261202"], 1, False)}}}',
        f'\\newcommand{{\\paDevMirDropMed}}{{{tex_num(dist["PA_ffl_dev_mirror"]["median"], 2, False)}}}',
        f'\\newcommand{{\\paDevMirDropIQR}}{{{tex_ci_bracket(dist["PA_ffl_dev_mirror"]["q25"], dist["PA_ffl_dev_mirror"]["q75"], 2, False)}}}',
        f'\\newcommand{{\\paDevMirDropUsers}}{{{dist["PA_ffl_dev_mirror"]["decrease"]}}}',
        f'\\newcommand{{\\paDevRawDropUsers}}{{{dist["PA_ffl_dev_RightWrist_1"]["decrease"]}}}',
        # Alternative calibrations on ffl dev-selected
        f'\\newcommand{{\\calBMirDrop}}{{{tex_num(b_sel["mirror_drop"]["mean"], 2, False)}}}',
        f'\\newcommand{{\\calBMirDropCI}}{{{tex_ci(b_sel["mirror_drop"]["seed_20261202"], 2, False)}}}',
        f'\\newcommand{{\\calBMirSdiffCI}}{{{tex_ci(b_sel["global_mirror_minus_left"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\calBFixMirDropCI}}{{{tex_ci(b_fix["mirror_drop"]["seed_20261202"], 2, False)}}}',
        f'\\newcommand{{\\calCMirDrop}}{{{tex_num(c_sel["mirror_drop"]["mean"], 2, False)}}}',
        f'\\newcommand{{\\calCMirDropCI}}{{{tex_ci(c_sel["mirror_drop"]["seed_20261202"], 2, False)}}}',
        f'\\newcommand{{\\calCMirSdiffCI}}{{{tex_ci(c_sel["global_mirror_minus_left"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\calCMirGain}}{{{tex_num(c_sel["mirror"]["gain"]["mean"], 2, True)}}}',
        f'\\newcommand{{\\calCFixMirDropCI}}{{{tex_ci(c_fix["mirror_drop"]["seed_20261202"], 2, False)}}}',
        # Deployment switching boundaries (dev-selected ffl)
        f'\\newcommand{{\\paDevRawGP}}{{{tex_ci(a_sel["raw_G_minus_raw_P"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\calBRawGP}}{{{tex_ci(b_sel["raw_G_minus_raw_P"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\calCRawGP}}{{{tex_ci(c_sel["raw_G_minus_raw_P"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\calCMirPG}}{{{tex_ci(c_sel["mirror_P_minus_mirror_G"]["seed_20261202"], 2, True)}}}',
        # Own global baselines (R2.3)
        f'\\newcommand{{\\saOwnDropCI}}{{{tex_ci(r23["FedAvg_Sa_head_ft"]["paired_drop_user_ci_20261202"], 2, False)}}}',
        f'\\newcommand{{\\dittoOwnDropCI}}{{{tex_ci(r23["Ditto"]["own_global_baseline"]["paired_drop_user_ci_20261202"], 2, False)}}}',
        f'\\newcommand{{\\dittoOwnBalDropCI}}{{{tex_ci(r23["Ditto"]["own_global_balanced_accuracy"]["paired_drop_user_ci_20261202"], 2, False)}}}',
        f'\\newcommand{{\\alaSrvDropCI}}{{{tex_ci(ala["own_global_server_acc"]["paired_drop_user_ci_20261202"], 2, False)}}}',
        f'\\newcommand{{\\alaSrvBalDropCI}}{{{tex_ci(ala["own_global_server_bal"]["paired_drop_user_ci_20261202"], 2, False)}}}',
        f'\\newcommand{{\\alaCliDropCI}}{{{tex_ci(ala["own_global_client_bn_acc"]["paired_drop_user_ci_20261202"], 2, False)}}}',
        f'\\newcommand{{\\alaCliBalDropCI}}{{{tex_ci(ala["own_global_client_bn_bal"]["paired_drop_user_ci_20261202"], 2, False)}}}',
        f'\\newcommand{{\\rodOwnDropCI}}{{{tex_ci(r23["FedROD"]["own_global_baseline"]["paired_drop_user_ci_20261202"], 2, True)}}}',
        f'\\newcommand{{\\rodOwnBalDropCI}}{{{tex_ci(r23["FedROD"]["own_global_balanced_accuracy"]["paired_drop_user_ci_20261202"], 2, True)}}}',
        # Coverage & filtering (R2.5)
        f'\\newcommand{{\\covTestMed}}{{{tq["median"]:.1f}}}',
        f'\\newcommand{{\\covTestQOne}}{{{tq["q25"]:.1f}}}',
        f'\\newcommand{{\\covBelowFifty}}{{{cov["count_below_50pct_test"]}}}',
        f'\\newcommand{{\\covBelowEighty}}{{{cov["count_below_80pct_test"]}}}',
        f'\\newcommand{{\\covFiftyN}}{{{cov["groups"]["0.5"]["n"]}}}',
        f'\\newcommand{{\\covEightyN}}{{{cov["groups"]["0.8"]["n"]}}}',
        f'\\newcommand{{\\covFiftyRestrict}}{{{tex_ci(cov["groups"]["0.5"]["restrict"], 2, True)}}}',
        f'\\newcommand{{\\covFiftyReweight}}{{{tex_ci(cov["groups"]["0.5"]["reweight"], 2, True)}}}',
        f'\\newcommand{{\\covEightyRestrict}}{{{tex_ci(cov["groups"]["0.8"]["restrict"], 2, True)}}}',
        f'\\newcommand{{\\covEightyReweight}}{{{tex_ci(cov["groups"]["0.8"]["reweight"], 2, True)}}}',
        f'\\newcommand{{\\covEightyStd}}{{{tex_ci(cov["groups"]["0.8"]["standardized"], 2, True)}}}',
        # Participant-level medians (R2.6)
        f'\\newcommand{{\\medPaPartRaw}}{{{tex_num(dist["PA_fl_RightWrist_1"]["median"], 2, True)}}}',
        f'\\newcommand{{\\iqrPaPartRaw}}{{{tex_ci_bracket(dist["PA_fl_RightWrist_1"]["q25"], dist["PA_fl_RightWrist_1"]["q75"], 2, True)}}}',
        f'\\newcommand{{\\medPaNewRaw}}{{{tex_num(dist["PA_ffl_RightWrist_1"]["median"], 2, True)}}}',
        f'\\newcommand{{\\iqrPaNewRaw}}{{{tex_ci_bracket(dist["PA_ffl_RightWrist_1"]["q25"], dist["PA_ffl_RightWrist_1"]["q75"], 2, True)}}}',
        f'\\newcommand{{\\medPaDevRaw}}{{{tex_num(dist["PA_ffl_dev_RightWrist_1"]["median"], 2, True)}}}',
        f'\\newcommand{{\\iqrPaDevRaw}}{{{tex_ci_bracket(dist["PA_ffl_dev_RightWrist_1"]["q25"], dist["PA_ffl_dev_RightWrist_1"]["q75"], 2, True)}}}',
        f'\\newcommand{{\\medCapPartRot}}{{{tex_num(dist["C24_v3_rot60"]["median"], 2, True)}}}',
        f'\\newcommand{{\\iqrCapPartRot}}{{{tex_ci_bracket(dist["C24_v3_rot60"]["q25"], dist["C24_v3_rot60"]["q75"], 2, True)}}}',
        f'\\newcommand{{\\decCapPartRot}}{{{dist["C24_v3_rot60"]["decrease"]}}}',
        f'\\newcommand{{\\medCapNewRot}}{{{tex_num(dist["C24_ffy_rot60"]["median"], 2, True)}}}',
        f'\\newcommand{{\\iqrCapNewRot}}{{{tex_ci_bracket(dist["C24_ffy_rot60"]["q25"], dist["C24_ffy_rot60"]["q75"], 2, True)}}}',
        f'\\newcommand{{\\decCapNewRot}}{{{dist["C24_ffy_rot60"]["decrease"]}}}',
        f'\\newcommand{{\\medCapReplay}}{{{tex_num(dist["C24_ffy_early"]["median"], 2, True)}}}',
        f'\\newcommand{{\\iqrCapReplay}}{{{tex_ci_bracket(dist["C24_ffy_early"]["q25"], dist["C24_ffy_early"]["q75"], 2, True)}}}',
        f'\\newcommand{{\\decCapReplay}}{{{dist["C24_ffy_early"]["decrease"]}}}',
        f'\\newcommand{{\\tieCapReplay}}{{{dist["C24_ffy_early"]["tie"]}}}',
    ]
    macros.extend(f'\\newcommand{{\\harm{arm}}}{{{harm[arm]}}}' for arm in ('A', 'B', 'C'))
    for group, label in [('fl', 'Part'), ('ffl', 'New')]:
        macros.append(f'\\newcommand{{\\sleep{label}}}{{{sleep_recall[group]:.1f}}}')

    # Strict local forward-only CAPTURE-24 replay controls (2026-12-04)
    f0 = fwd['arms']['F0_pre12_early_cap_pooled']
    f1 = fwd['arms']['F1_strict_pre11_pooled']
    f2 = fwd['arms']['F2_strict_pre11_infold_dev']
    inv_stats = fwd['invariance_audit']['cohort_149_stats']
    macros.extend([
        f'% Strict forward verification fingerprint: {sig_fwd}',
        f'\\newcommand{{\\capHitTrCap}}{{{inv_stats["hit_train_cap_full_recording"]}}}',
        f'\\newcommand{{\\capHitEnrCap}}{{{inv_stats["hit_enr_cap_full_recording"]}}}',
        f'\\newcommand{{\\fwdFzeroGainOne}}{{{tex_num(f0["benefit_P_minus_S"]["mean"], 1, True)}}}',
        f'\\newcommand{{\\fwdFzeroGainCI}}{{{tex_ci(f0["benefit_P_minus_S"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFzeroDiffOrigCI}}{{{tex_ci([f0["paired_diff_vs_orig_early"]["mean"]] + f0["paired_diff_vs_orig_early"]["ci_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFoneGainOne}}{{{tex_num(f1["benefit_P_minus_S"]["mean"], 1, True)}}}',
        f'\\newcommand{{\\fwdFoneGainCI}}{{{tex_ci(f1["benefit_P_minus_S"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFoneDiffOrigCI}}{{{tex_ci([f1["paired_diff_vs_orig_early"]["mean"]] + f1["paired_diff_vs_orig_early"]["ci_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFoneDropAllCI}}{{{tex_ci([f1["paired_drop_vs_all_period"]["mean"]] + f1["paired_drop_vs_all_period"]["ci_20261202"], 2, False)}}}',
        f'\\newcommand{{\\fwdFoneDropAllMed}}{{{tex_num(f1["paired_drop_vs_all_period"]["median"], 2, True)}}}',
        f'\\newcommand{{\\fwdFoneRestrictAll}}{{{tex_ci(f1["coverage_and_standardization"]["groups_test_coverage"]["0.0"]["restrict"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFoneReweightAll}}{{{tex_ci(f1["coverage_and_standardization"]["groups_test_coverage"]["0.0"]["reweight"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFoneStdAll}}{{{tex_ci(f1["coverage_and_standardization"]["groups_test_coverage"]["0.0"]["standardized"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFoneRestrictEighty}}{{{tex_ci(f1["coverage_and_standardization"]["groups_test_coverage"]["0.8"]["restrict"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFoneReweightEighty}}{{{tex_ci(f1["coverage_and_standardization"]["groups_test_coverage"]["0.8"]["reweight"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFoneStdEighty}}{{{tex_ci(f1["coverage_and_standardization"]["groups_test_coverage"]["0.8"]["standardized"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFoneEightyN}}{{{f1["coverage_and_standardization"]["groups_test_coverage"]["0.8"]["n"]}}}',
        f'\\newcommand{{\\fwdFoneJointEightyN}}{{{f1["coverage_and_standardization"]["groups_joint_min_coverage"]["0.8"]["n"]}}}',
        f'\\newcommand{{\\fwdFoneJointEightyStd}}{{{tex_ci(f1["coverage_and_standardization"]["groups_joint_min_coverage"]["0.8"]["standardized"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFtwoGainOne}}{{{tex_num(f2["benefit_P_minus_S"]["mean"], 1, True)}}}',
        f'\\newcommand{{\\fwdFtwoGainCI}}{{{tex_ci(f2["benefit_P_minus_S"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFtwoDiffOrigCI}}{{{tex_ci([f2["paired_diff_vs_orig_early"]["mean"]] + f2["paired_diff_vs_orig_early"]["ci_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFtwoDropAllCI}}{{{tex_ci([f2["paired_drop_vs_all_period"]["mean"]] + f2["paired_drop_vs_all_period"]["ci_20261202"], 2, False)}}}',
        f'\\newcommand{{\\fwdFtwoStdAll}}{{{tex_ci(f2["coverage_and_standardization"]["groups_test_coverage"]["0.0"]["standardized"]["seed_20261202"], 2, True)}}}',
        f'\\newcommand{{\\fwdFtwoStdEighty}}{{{tex_ci(f2["coverage_and_standardization"]["groups_test_coverage"]["0.8"]["standardized"]["seed_20261202"], 2, True)}}}',
    ])
    (TEX_DIR / 'generated_revision_macros.tex').write_text('\n'.join(macros) + '\n', encoding='utf-8')

    # 2. generated_tab_wrist_sensitivity.tex (Appendix B: In-fold selection & three global calibrations)
    def wrist_tex_row(grp: str, arm: str, label: str) -> str:
        r = w['arms'][f'{grp}_{arm}']
        return (
            f'{label} & {r["left"]["S"]["mean"]:.1f} & {r["mirror"]["S"]["mean"]:.1f} & '
            f'{tex_num(r["left"]["gain"]["mean"], 2, True)} & '
            f'{tex_num(r["mirror"]["gain"]["mean"], 2, True)} & '
            f'{tex_ci(r["mirror_drop"]["seed_20261202"], 2, False)} & '
            f'{tex_ci(r["global_mirror_minus_left"]["seed_20261202"], 2, True)} & '
            f'{tex_ci(r["raw_G_minus_raw_P"]["seed_20261202"], 2, True)} \\\\'
        )

    tab_wrist = [
        '% Auto-generated from wrist_summary.json.',
        '\\begin{table*}[!tp]',
        '\\caption{PAAWS calibration and setting sensitivity ($n=19$). L and M denote left and mirrored right wrist. Accuracies are percentages, contrasts are points with 95\\% user bootstrap intervals (2{,}000 revision resamples, seed 20261202; three training seeds averaged within user). Repeated baseline rows use different bootstrap draws in the main tables. For held-out A, the pooled and fixed settings coincide in all seeds.}\\label{tab:wrist-sensitivity}',
        '\\centering\\footnotesize\\setlength{\\tabcolsep}{2.4pt}',
        '\\begin{tabular}{@{}lrrrrccc@{}}\\toprule',
        'Calibration and selection & L $S$ & M $S$ & L $\\Delta$ & M $\\Delta$ & L$-$M $\\Delta$ [95\\% CI] & M $S-$L $S$ [95\\% CI] & Raw $G-P$ [95\\% CI]\\\\\\midrule',
        '\\multicolumn{8}{@{}l}{\\textit{Federation-held-out users (5 folds; in-fold dev selection excludes the 3--4 evaluated users)}}\\\\',
        wrist_tex_row('ffl', 'original', 'A: Full-cov CCVR, pooled (baseline)'),
        wrist_tex_row('ffl', 'A_selected', 'A: Full-cov CCVR, in-fold dev'),
        wrist_tex_row('ffl', 'B_selected', 'B: Native head, in-fold dev'),
        wrist_tex_row('ffl', 'B_fixed', 'B: Native head, fixed (30, 0.05)'),
        wrist_tex_row('ffl', 'C_selected', 'C: Diag-cov CCVR, in-fold dev'),
        wrist_tex_row('ffl', 'C_fixed', 'C: Diag-cov CCVR, fixed (30, 0.05)'),
        '\\midrule',
        '\\multicolumn{8}{@{}l}{\\textit{Participating users (all 19 clients in federation; pooled 19-client selection)}}\\\\',
        wrist_tex_row('fl', 'original', 'A: Full-cov CCVR, pooled (baseline)'),
        wrist_tex_row('fl', 'A_fixed', 'A: Full-cov CCVR, fixed (30, 0.05)'),
        wrist_tex_row('fl', 'B_selected', 'B: Native head, pooled'),
        wrist_tex_row('fl', 'B_fixed', 'B: Native head, fixed (30, 0.05)'),
        wrist_tex_row('fl', 'C_selected', 'C: Diag-cov CCVR, pooled'),
        wrist_tex_row('fl', 'C_fixed', 'C: Diag-cov CCVR, fixed (30, 0.05)'),
        '\\bottomrule\\end{tabular}',
        '\\end{table*}',
    ]
    (TEX_DIR / 'generated_tab_wrist_sensitivity.tex').write_text('\n'.join(tab_wrist) + '\n', encoding='utf-8')

    # 3. generated_tab_own_global.tex (Table VI panel (c) rows — included directly in Table VI!)
    def own_row(label: str, blk: dict, metric_tag: str = 'Acc') -> str:
        s_b = f'{blk["global_before_mean"]:.1f}'
        ben_b = f'{tex_num(blk["benefit_before_mean"], 1, True)} [{tex_num(blk["benefit_before_seed_minmax"][0], 1, True)}, {tex_num(blk["benefit_before_seed_minmax"][1], 1, True)}]'
        ben_a = f'{tex_num(blk["benefit_after_mean"], 1, True)} [{tex_num(blk["benefit_after_seed_minmax"][0], 1, True)}, {tex_num(blk["benefit_after_seed_minmax"][1], 1, True)}]'
        drop_mm = f'{tex_num(blk["paired_drop_mean"], 1, True)} [{tex_num(blk["paired_drop_seed_minmax"][0], 1, True)}, {tex_num(blk["paired_drop_seed_minmax"][1], 1, True)}]'
        ci_u = tex_ci_bracket(blk['paired_drop_user_ci_20261202'][1], blk['paired_drop_user_ci_20261202'][2], 1, True)
        return f'{label} & {metric_tag} & {s_b} & {ben_b} & {ben_a} & {drop_mm} & {ci_u} \\\\'

    tab_own = [
        '% Auto-generated from r23_results.json and fedala_r23_results.json.',
        '\\par\\medskip\\textit{(c) Rotation contrast relative to each method\'s own round-480 global model ($n=150$, three seeds)}\\par\\smallskip',
        '\\begin{tabular}{@{}L{4.25cm}crcccc@{}}\\toprule',
        'Method and own-global reference & Metric & Own $S$ & Benefit before & Benefit after & Paired decrease (3-seed range) & User 95\\% CI\\\\\\midrule',
        own_row('FedAvg only ($S_a$), head FT', r23['FedAvg_Sa_head_ft'], 'Acc'),
        own_row('Ditto vs.\\ own round-480 global', r23['Ditto']['own_global_baseline'], 'Acc'),
        own_row('Ditto vs.\\ own round-480 global', r23['Ditto']['own_global_balanced_accuracy'], 'Bal'),
        own_row('FedALA vs.\\ server global (server BN)', ala['own_global_server_acc'], 'Acc'),
        own_row('FedALA vs.\\ server global (server BN)', ala['own_global_server_bal'], 'Bal'),
        own_row('FedALA vs.\\ server weights + client BN', ala['own_global_client_bn_acc'], 'Acc'),
        own_row('FedALA vs.\\ server weights + client BN', ala['own_global_client_bn_bal'], 'Bal'),
        own_row('FedRoD vs.\\ own generic head$^{\\dagger}$', r23['FedROD']['own_global_baseline'], 'Acc'),
        own_row('FedRoD vs.\\ own generic head$^{\\dagger}$', r23['FedROD']['own_global_balanced_accuracy'], 'Bal'),
        '\\bottomrule\\end{tabular}',
    ]
    (TEX_DIR / 'generated_tab_own_global.tex').write_text('\n'.join(tab_own) + '\n', encoding='utf-8')

    # 4. generated_tab_coverage.tex (Appendix C: R2.5 coverage quantiles + sensitivity)
    tab_cov = [
        '\\begin{table}[!t]',
        '\\caption{Common-activity coverage and sensitivity in 149 CAPTURE-24 users. Common classes have at least one adaptation and five scoring windows. Panel (b) gives point estimates and 95\\% user intervals from 2{,}000 revision resamples after averaging three seeds per user. The all-user observed mean matches Table~\\ref{tab:deployment}, which uses the original bootstrap draws.}\\label{tab:coverage-sensitivity}',
        '\\centering\\footnotesize',
        '\\textit{(a) Windows in common classes (\\%)}\\par\\smallskip',
        '{\\setlength{\\tabcolsep}{2pt}\\begin{tabular}{@{}lrrrrrrrrr@{}}\\toprule',
        'Pool & Mean & Min & P5 & P10 & Q1 & Med. & Q3 & P90 & Max\\\\\\midrule',
    ]
    quantiles = ('min', 'p5', 'p10', 'q25', 'median', 'q75', 'p90', 'max')
    for label, mean, values in [
        ('Scoring', cov['test_coverage_mean_pct'], tq),
        ('Adaptation', cov['train_coverage_mean_pct'], trq),
    ]:
        cells = [f'{mean:.1f}', *(f'{values[key]:.1f}' for key in quantiles)]
        tab_cov.append(label + ' & ' + ' & '.join(cells) + r' \\')
    groups = [cov['groups'][threshold] for threshold in ('0.0', '0.5', '0.8')]
    tab_cov.extend([
        '\\bottomrule\\end{tabular}}\\par\\smallskip',
        '\\textit{(b) Benefit and increments by minimum scoring coverage (points)}\\par\\smallskip',
        '\\begin{tabular}{@{}lccc@{}}\\toprule',
        '& ' + ' & '.join((f'{title} ($n={group["n"]}$)' for title, group in
                          zip(('All', r'50\%', r'80\%'), groups))) + r'\\\midrule',
    ])
    for key, label in [('obs', 'Observed'), ('seen', 'Common'), ('standardized', 'Standardized'),
                       ('restrict', 'Restriction'), ('reweight', 'Reweighting')]:
        cells = []
        for group in groups:
            mean, lo, hi = group[key]
            cells.append(r'\shortstack{' + tex_num(mean, 2, True) + r'\\[0pt]'
                         + tex_ci_bracket(lo, hi, 2, True) + '}')
        tab_cov.append(label + ' & ' + ' & '.join(cells) + r'\\[2pt]')
    tab_cov.extend([r'\bottomrule\end{tabular}', r'\end{table}'])
    (TEX_DIR / 'generated_tab_coverage.tex').write_text('\n'.join(tab_cov) + '\n', encoding='utf-8')

    # 5. generated_tab_participant_dist.tex (Appendix B: R2.6 all 9 participant-level distributions)
    dist_rows_spec = [
        ('PA_fl_RightWrist_1', 'PAAWS, participating, raw right wrist'),
        ('PA_fl_mirror', 'PAAWS, participating, mirrored right wrist'),
        ('PA_ffl_RightWrist_1', 'PAAWS, fed.-held-out (pooled), raw right wrist'),
        ('PA_ffl_mirror', 'PAAWS, fed.-held-out (pooled), mirrored right wrist'),
        ('PA_ffl_dev_RightWrist_1', 'PAAWS, sel.-held-out (in-fold dev), raw right wrist'),
        ('PA_ffl_dev_mirror', 'PAAWS, sel.-held-out (in-fold dev), mirrored right wrist'),
        ('C24_v3_rot60', 'CAPTURE-24, participating, 60$^\\circ$ rotation'),
        ('C24_ffy_rot60', 'CAPTURE-24, fed.-held-out, 60$^\\circ$ rotation'),
        ('C24_ffy_early', 'CAPTURE-24, fed.-held-out, same-day replay'),
    ]
    tab_dist = [
        '% Auto-generated from summary.json.',
        '\\begin{table*}[!tp]',
        '\\caption{Participant-level distributions of paired personalization benefit decrease ($\\Delta_{\\mathrm{before}}-\\Delta_{\\mathrm{after}}$ in percentage points, averaged over three seeds within user). Mean intervals are 95\\% user-level bootstraps (seed 20261202). Repeated comparisons use the revision resamples here and the original draws in the main figures. Ties are within $10^{-10}$ points of zero. Same-day replay is defined for federation-held-out users only.}\\label{tab:participant-dist}',
        '\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}',
        '\\begin{tabular}{@{}L{6.2cm}rcrrrr@{}}\\toprule',
        'Comparison and user group & $n$ & Mean [95\\% CI] & Median & [Q1, Q3] & Min / Max & Dec / tie / inc\\\\\\midrule',
    ]
    for k, lbl in dist_rows_spec:
        v = dist[k]
        mci = f'{tex_num(v["mean"], 2, True)} [{tex_num(v["ci_20261202"][0], 2, True)}, {tex_num(v["ci_20261202"][1], 2, True)}]'
        iqr_s = f'[{tex_num(v["q25"], 2, True)}, {tex_num(v["q75"], 2, True)}]'
        mm_s = f'{tex_num(v["min"], 2, True)} / {tex_num(v["max"], 2, True)}'
        cnt_s = f'{v["decrease"]} / {v["tie"]} / {v["increase"]}'
        tab_dist.append(f'{lbl} & {v["n"]} & {mci} & {tex_num(v["median"], 2, True)} & {iqr_s} & {mm_s} & {cnt_s} \\\\')
    tab_dist += ['\\bottomrule\\end{tabular}', '\\end{table*}']
    (TEX_DIR / 'generated_tab_participant_dist.tex').write_text('\n'.join(tab_dist) + '\n', encoding='utf-8')

    print('Wrote revision tables and numerical macros to', TEX_DIR)


if __name__ == '__main__':
    main()
