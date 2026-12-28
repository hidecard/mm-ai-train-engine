//! Active-learning tests: known-answer entropy/margin/least-confidence
//! values, ensemble disagreement (vote entropy + probability
//! variance), ranking order and deterministic ties per strategy,
//! top-k selection, CSV/model entry points (single MLP, ensemble,
//! JSON bytes, selected-rows CSV), and malformed-input errors.

use mm_ai_train_engine::active::{
    active_ensemble, active_model_bytes, active_model_file, ensemble_disagreement, entropy,
    least_confidence, margin, rank_ensemble_probabilities, rank_probabilities, select_top_k,
    uncertainty, uncertainty_from_logits, uncertainty_from_member_probabilities, ActiveConfig,
    Strategy,
};
use mm_ai_train_engine::checkpoint::{model_to_json_string, ModelFile};
use mm_ai_train_engine::ensemble::EnsembleModel;
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::rng::Rng;

fn approx(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "expected {expected}, got {actual}"
    );
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

/// Hand-weighted `[in, out]` MLP (same helper shape as evaluate tests).
fn linear_mlp(weights: &[&[f32]]) -> Mlp {
    let input_dim = weights.len();
    let output_dim = weights[0].len();
    let mut model = Mlp::new(&[input_dim, output_dim], Activation::Relu, &mut Rng::new(0)).unwrap();
    let params = model.params_mut();
    for (i, row) in weights.iter().enumerate() {
        params[0].data[i * output_dim..(i + 1) * output_dim].copy_from_slice(row);
    }
    params[1].data.iter_mut().for_each(|b| *b = 0.0);
    model
}

/// Classification ModelFile: logits `[-2*s, 2*s]` for standardized
/// first feature `s`; second feature ignored. Classes neg/pos, so
/// `s = 0` is a coin flip and `|s|` large is confident.
fn signal_model_file() -> ModelFile {
    let mlp = linear_mlp(&[&[-2.0, 2.0], &[0.0, 0.0]]);
    ModelFile {
        sizes: vec![2, 2],
        activation: Activation::Relu,
        classification: true,
        feature_names: names(&["signal", "noise"]),
        label_name: "label".to_string(),
        class_names: names(&["neg", "pos"]),
        output_names: Vec::new(),
        mean: vec![0.0, 0.0],
        std: vec![1.0, 1.0],
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.0,
        final_accuracy: Some(1.0),
        params: mlp.params().to_vec(),
    }
}

/// Same shape as [`signal_model_file`] but with the signal flipped:
/// logits `[2*s, -2*s]`, so it disagrees with the first model
/// whenever `s != 0`.
fn flipped_model_file() -> ModelFile {
    let mut model = signal_model_file();
    let mlp = linear_mlp(&[&[2.0, -2.0], &[0.0, 0.0]]);
    model.params = mlp.params().to_vec();
    model
}

// ------------------------------------------------------------ pure scores

#[test]
fn entropy_known_values() {
    // Coin flip: ln 2. One-hot: 0. Uniform over 4: ln 4.
    approx(entropy(&[0.5, 0.5]).unwrap(), std::f64::consts::LN_2);
    approx(entropy(&[1.0, 0.0]).unwrap(), 0.0);
    approx(entropy(&[0.25, 0.25, 0.25, 0.25]).unwrap(), 4.0f64.ln());
    // -(0.9 ln 0.9 + 0.1 ln 0.1), computed by hand.
    approx(entropy(&[0.9, 0.1]).unwrap(), 0.3250829733914482);
    // Order of classes does not matter.
    approx(
        entropy(&[0.1, 0.2, 0.7]).unwrap(),
        entropy(&[0.7, 0.1, 0.2]).unwrap(),
    );
}

#[test]
fn margin_and_least_confidence_known_values() {
    approx(margin(&[0.7, 0.2, 0.1]).unwrap(), 0.5);
    approx(margin(&[0.5, 0.5]).unwrap(), 0.0);
    approx(margin(&[1.0, 0.0, 0.0]).unwrap(), 1.0);
    // Margin only sees the top two, however the rest splits.
    approx(margin(&[0.4, 0.3, 0.3]).unwrap(), 0.1);

    approx(least_confidence(&[0.7, 0.2, 0.1]).unwrap(), 0.3);
    approx(least_confidence(&[0.5, 0.5]).unwrap(), 0.5);
    approx(least_confidence(&[1.0, 0.0]).unwrap(), 0.0);
    approx(least_confidence(&[0.25, 0.25, 0.25, 0.25]).unwrap(), 0.75);
}

#[test]
fn uncertainty_summary_fields() {
    let summary = uncertainty(&[0.1, 0.7, 0.2]).unwrap();
    assert_eq!(summary.predicted_class, 1);
    approx(summary.top_prob, 0.7);
    approx(summary.second_prob, 0.2);
    approx(summary.margin, 0.5);
    approx(summary.least_confidence, 0.3);
    approx(summary.normalized_entropy, summary.entropy / 3.0f64.ln());
    assert!(summary.disagreement.is_none());

    // Uniform: normalized entropy is exactly 1; tie for argmax goes
    // to the earliest class.
    let uniform = uncertainty(&[0.25, 0.25, 0.25, 0.25]).unwrap();
    approx(uniform.normalized_entropy, 1.0);
    assert_eq!(uniform.predicted_class, 0);

    // Slightly-off sums within tolerance renormalize.
    let renormalized = uncertainty(&[0.5004, 0.5004]).unwrap();
    approx(renormalized.top_prob, 0.5);
    approx(renormalized.entropy, std::f64::consts::LN_2);
}

#[test]
fn uncertainty_from_logits_softmaxes() {
    // Equal logits = coin flip.
    let summary = uncertainty_from_logits(&[3.0, 3.0]).unwrap();
    approx(summary.entropy, std::f64::consts::LN_2);
    approx(summary.top_prob, 0.5);
    // Logits [ln 9, 0] give p = [0.9, 0.1].
    let summary = uncertainty_from_logits(&[9.0f32.ln(), 0.0]).unwrap();
    assert!((summary.top_prob - 0.9).abs() < 1e-6);
    assert_eq!(summary.predicted_class, 0);
    assert!(uncertainty_from_logits(&[1.0]).is_err());
    assert!(uncertainty_from_logits(&[f32::NAN, 0.0]).is_err());
    assert!(uncertainty_from_logits(&[f32::INFINITY, 0.0]).is_err());
}

#[test]
fn strategy_names_round_trip() {
    for strategy in [
        Strategy::Entropy,
        Strategy::Margin,
        Strategy::LeastConfidence,
        Strategy::Disagreement,
    ] {
        assert_eq!(Strategy::from_name(strategy.name()), Some(strategy));
    }
    assert_eq!(
        Strategy::from_name("Least_Confidence"),
        Some(Strategy::LeastConfidence)
    );
    assert_eq!(Strategy::from_name("random"), None);
    assert_eq!(Strategy::default(), Strategy::Entropy);
}

// ------------------------------------------------------------- disagreement

#[test]
fn disagreement_known_values() {
    // Two members voting opposite classes with certainty: vote
    // entropy ln 2, per-class variance 0.25 (values {1, 0}).
    let split = ensemble_disagreement(&[vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap();
    assert_eq!(split.member_count, 2);
    assert_eq!(split.votes, vec![1, 1]);
    approx(split.vote_entropy, std::f64::consts::LN_2);
    approx(split.normalized_vote_entropy, 1.0);
    approx(split.mean_prob_variance, 0.25);
    approx(split.max_prob_variance, 0.25);

    // Members agree on the class but differ in confidence: vote
    // entropy 0, variance 0.01 per class (values {0.9, 0.7} / {0.1, 0.3}).
    let agree = ensemble_disagreement(&[vec![0.9, 0.1], vec![0.7, 0.3]]).unwrap();
    assert_eq!(agree.votes, vec![2, 0]);
    approx(agree.vote_entropy, 0.0);
    approx(agree.mean_prob_variance, 0.01);
    approx(agree.max_prob_variance, 0.01);

    // Three members, votes 2-1: -(2/3 ln 2/3 + 1/3 ln 1/3).
    let three = ensemble_disagreement(&[vec![0.8, 0.2], vec![0.6, 0.4], vec![0.3, 0.7]]).unwrap();
    assert_eq!(three.votes, vec![2, 1]);
    approx(three.vote_entropy, 0.6365141682948128);

    // A single member trivially agrees with itself.
    let solo = ensemble_disagreement(&[vec![0.3, 0.7]]).unwrap();
    approx(solo.vote_entropy, 0.0);
    approx(solo.mean_prob_variance, 0.0);
}

#[test]
fn member_uncertainty_uses_mean_probabilities() {
    // Members [1, 0] and [0, 1]: mean is a coin flip (entropy ln 2,
    // margin 0) and disagreement is maximal.
    let summary = uncertainty_from_member_probabilities(&[vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap();
    approx(summary.entropy, std::f64::consts::LN_2);
    approx(summary.margin, 0.0);
    approx(summary.least_confidence, 0.5);
    let disagreement = summary.disagreement.as_ref().expect("member disagreement");
    approx(disagreement.vote_entropy, std::f64::consts::LN_2);
    approx(
        summary.score(Strategy::Disagreement).unwrap(),
        std::f64::consts::LN_2,
    );
    // Margin score is flipped so larger = more uncertain.
    approx(summary.score(Strategy::Margin).unwrap(), 1.0);

    // Without members, the disagreement score is a clear error.
    let solo = uncertainty(&[0.5, 0.5]).unwrap();
    let err = solo.score(Strategy::Disagreement).unwrap_err();
    assert!(err.to_string().contains("ensemble"), "{err}");
}

// ---------------------------------------------------------------- ranking

#[test]
fn ranking_order_per_strategy() {
    let rows = vec![
        vec![0.99, 0.01], // confident
        vec![0.5, 0.5],   // coin flip: most uncertain everywhere
        vec![0.8, 0.2],
        vec![0.6, 0.4],
    ];
    for strategy in [
        Strategy::Entropy,
        Strategy::Margin,
        Strategy::LeastConfidence,
    ] {
        let ranked = rank_probabilities(&rows, strategy).unwrap();
        let order: Vec<usize> = ranked.iter().map(|row| row.index).collect();
        assert_eq!(order, vec![1, 3, 2, 0], "strategy {}", strategy.name());
        let ranks: Vec<usize> = ranked.iter().map(|row| row.rank).collect();
        assert_eq!(ranks, vec![1, 2, 3, 4]);
        // Scores descend.
        assert!(ranked.windows(2).all(|pair| pair[0].score >= pair[1].score));
    }
}

#[test]
fn strategies_can_disagree_on_order() {
    // Entropy sees the tail: [0.5, 0.25, 0.25] beats [0.5, 0.5, 0]
    // on entropy, but margin/least-confidence tie them (same top1,
    // margin 0.25 vs 0.0 actually separates them the other way).
    let rows = vec![vec![0.5, 0.5, 0.0], vec![0.5, 0.25, 0.25]];
    let by_entropy = rank_probabilities(&rows, Strategy::Entropy).unwrap();
    assert_eq!(by_entropy[0].index, 1);
    let by_margin = rank_probabilities(&rows, Strategy::Margin).unwrap();
    assert_eq!(by_margin[0].index, 0);
    // Least-confidence ties (both top1 = 0.5): earlier row first.
    let by_least = rank_probabilities(&rows, Strategy::LeastConfidence).unwrap();
    assert_eq!(by_least[0].index, 0);
    approx(by_least[0].score, by_least[1].score);
}

#[test]
fn ranking_ties_break_by_row_index() {
    let rows = vec![
        vec![0.5, 0.5],
        vec![0.9, 0.1],
        vec![0.5, 0.5],
        vec![0.5, 0.5],
    ];
    let ranked = rank_probabilities(&rows, Strategy::Entropy).unwrap();
    let order: Vec<usize> = ranked.iter().map(|row| row.index).collect();
    assert_eq!(order, vec![0, 2, 3, 1]);
}

#[test]
fn ensemble_ranking_by_disagreement() {
    // Row 0: members split. Row 1: members agree confidently.
    // Row 2: members agree but are individually unsure (mean is a
    // coin flip, yet vote entropy is 0 — disagreement and entropy
    // rank it oppositely, which is the point of the strategy).
    let rows = vec![
        vec![vec![0.9, 0.1], vec![0.1, 0.9]],
        vec![vec![0.95, 0.05], vec![0.9, 0.1]],
        vec![vec![0.51, 0.49], vec![0.51, 0.49]],
    ];
    let by_disagreement = rank_ensemble_probabilities(&rows, Strategy::Disagreement).unwrap();
    let order: Vec<usize> = by_disagreement.iter().map(|row| row.index).collect();
    assert_eq!(order, vec![0, 1, 2]);
    approx(by_disagreement[0].score, std::f64::consts::LN_2);
    assert!(by_disagreement[0].uncertainty.disagreement.is_some());

    let by_entropy = rank_ensemble_probabilities(&rows, Strategy::Entropy).unwrap();
    assert_eq!(by_entropy[0].index, 0); // mean [0.5, 0.5]
    assert_eq!(by_entropy[1].index, 2); // mean [0.51, 0.49]
    assert_eq!(by_entropy[2].index, 1);
}

#[test]
fn top_k_selection_and_errors() {
    let rows = vec![vec![0.99, 0.01], vec![0.5, 0.5], vec![0.8, 0.2]];
    let ranked = rank_probabilities(&rows, Strategy::Entropy).unwrap();
    let query = select_top_k(&ranked, 2).unwrap();
    assert_eq!(query.len(), 2);
    assert_eq!(query[0].index, 1);
    assert_eq!(query[1].index, 2);
    assert_eq!(select_top_k(&ranked, 3).unwrap().len(), 3);

    let err = select_top_k(&ranked, 0).unwrap_err();
    assert!(err.to_string().contains("top_k"), "{err}");
    let err = select_top_k(&ranked, 4).unwrap_err();
    assert!(err.to_string().contains("exceeds the pool size 3"), "{err}");
}

// ------------------------------------------------------------------ errors

#[test]
fn probability_validation_errors() {
    assert!(entropy(&[]).is_err());
    assert!(entropy(&[1.0]).is_err()); // one class
    assert!(entropy(&[0.5, -0.1]).is_err()); // negative (and bad sum)
    assert!(entropy(&[f64::NAN, 0.5]).is_err());
    assert!(entropy(&[f64::INFINITY, 0.0]).is_err());
    assert!(entropy(&[0.0, 0.0]).is_err()); // sums to 0
                                            // Logits passed as probabilities: clear error, not a rescale.
    let err = entropy(&[2.0, 1.0]).unwrap_err();
    assert!(err.to_string().contains("not logits"), "{err}");
    let err = margin(&[0.3, 0.3]).unwrap_err();
    assert!(err.to_string().contains("sum to 0.6"), "{err}");
}

#[test]
fn ranking_and_disagreement_errors() {
    // Disagreement without members.
    let err = rank_probabilities(&[vec![0.5, 0.5]], Strategy::Disagreement).unwrap_err();
    assert!(
        err.to_string().contains("rank_ensemble_probabilities"),
        "{err}"
    );
    // Bad row is named by index.
    let err = rank_probabilities(&[vec![0.5, 0.5], vec![2.0, 1.0]], Strategy::Entropy).unwrap_err();
    assert!(err.to_string().contains("pool row 1"), "{err}");
    // Empty pool ranks empty (not an error).
    assert!(rank_probabilities(&[], Strategy::Entropy)
        .unwrap()
        .is_empty());
    assert!(rank_ensemble_probabilities(&[], Strategy::Entropy)
        .unwrap()
        .is_empty());

    // Member shape problems.
    assert!(ensemble_disagreement(&[]).is_err());
    let err = ensemble_disagreement(&[vec![0.5, 0.5], vec![0.2, 0.3, 0.5]]).unwrap_err();
    assert!(err.to_string().contains("member 1"), "{err}");
    // Disagreement ranking needs 2+ members per row.
    let err =
        rank_ensemble_probabilities(&[vec![vec![0.5, 0.5]]], Strategy::Disagreement).unwrap_err();
    assert!(err.to_string().contains("at least 2 members"), "{err}");
    // ...but entropy ranking of a 1-member "ensemble" is fine.
    assert_eq!(
        rank_ensemble_probabilities(&[vec![vec![0.5, 0.5]]], Strategy::Entropy)
            .unwrap()
            .len(),
        1
    );
}

// ------------------------------------------------------------ CSV / models

const POOL_CSV: &str = "id,signal,noise,label\n\
                        a,3.0,0.0,\n\
                        b,0.0,1.0,\n\
                        c,-3.0,0.0,\n\
                        d,0.25,0.0,\n";

#[test]
fn active_model_file_ranks_pool_and_selects_top_k() {
    let model = signal_model_file();
    let config = ActiveConfig::default().with_top_k(2);
    let report = active_model_file(&model, POOL_CSV, &config).unwrap();

    assert_eq!(report.pool_rows, 4);
    assert_eq!(report.feature_names, names(&["signal", "noise"]));
    assert_eq!(report.class_names, names(&["neg", "pos"]));
    // b (signal 0) is the coin flip; d (0.25) next; a/c confident.
    let order: Vec<usize> = report.entries.iter().map(|row| row.index).collect();
    assert_eq!(order, vec![1, 3, 0, 2]);
    assert_eq!(report.selected_rows().len(), 2);
    assert_eq!(report.entries[0].predicted_class_name, "neg"); // tie -> earliest
    approx(report.entries[0].score, std::f64::consts::LN_2);
    assert!(report.entries[0].uncertainty.disagreement.is_none());
    assert!(report.notes.iter().any(|note| note.contains("heuristics")));

    // Selected CSV preserves every original column (id + empty
    // label to fill in), in ranked order.
    assert_eq!(
        report.selected_csv(),
        "id,signal,noise,label\nb,0.0,1.0,\nd,0.25,0.0,\n"
    );
    // With-scores variant appends inspection columns.
    let with_scores = report.selected_csv_with_scores().unwrap();
    let mut lines = with_scores.lines();
    assert_eq!(
        lines.next().unwrap(),
        "id,signal,noise,label,active_rank,uncertainty_score,predicted_class,\
         entropy,margin,least_confidence,vote_entropy,mean_prob_variance"
    );
    assert!(lines
        .next()
        .unwrap()
        .starts_with("b,0.0,1.0,,1,0.693147,neg,"));

    // Text + JSON renderings carry the headline facts.
    let text = report.to_text();
    assert!(text.contains("strategy entropy"), "{text}");
    assert!(text.contains("selected 2"), "{text}");
    let json = report.to_json();
    assert!(json.contains("\"strategy\":\"entropy\""), "{json}");
    assert!(json.contains("\"pool_rows\":4"), "{json}");
    assert!(json.contains("\"top_k\":2"), "{json}");
    assert!(json.contains("\"disagreement\":null"), "{json}");
}

#[test]
fn active_without_top_k_selects_whole_pool() {
    let model = signal_model_file();
    let report = active_model_file(&model, POOL_CSV, &ActiveConfig::default()).unwrap();
    assert_eq!(report.selected_rows().len(), 4);
    assert_eq!(report.selected_csv().lines().count(), 5); // header + 4
    assert!(report.to_json().contains("\"top_k\":null"));
}

#[test]
fn active_ensemble_disagreement_strategy() {
    // Two members with opposite signals: they disagree on every
    // nonzero-signal row and tie (both vote neg) on signal 0.
    let ensemble = EnsembleModel::new(vec![signal_model_file(), flipped_model_file()]).unwrap();
    let config = ActiveConfig::default()
        .with_strategy(Strategy::Disagreement)
        .with_top_k(3);
    let report = active_ensemble(&ensemble, POOL_CSV, &config).unwrap();
    // a, c, d split the vote (score ln 2, tie by index); b last.
    let order: Vec<usize> = report.entries.iter().map(|row| row.index).collect();
    assert_eq!(order, vec![0, 2, 3, 1]);
    approx(report.entries[0].score, std::f64::consts::LN_2);
    let disagreement = report.entries[0]
        .uncertainty
        .disagreement
        .as_ref()
        .expect("ensemble disagreement");
    assert_eq!(disagreement.votes, vec![1, 1]);
    assert!(disagreement.mean_prob_variance > 0.0);
    // Mean probabilities are the coin flip the split implies.
    approx(report.entries[0].probabilities[0], 0.5);
    assert!(report.to_json().contains("\"vote_entropy\""));

    // Entropy on the same ensemble also works and carries disagreement.
    let report = active_ensemble(&ensemble, POOL_CSV, &ActiveConfig::default()).unwrap();
    assert!(report.entries[0].uncertainty.disagreement.is_some());
}

#[test]
fn active_model_bytes_json_round_trip() {
    let model = signal_model_file();
    let json = model_to_json_string(&model).unwrap();
    let report = active_model_bytes(
        json.as_bytes(),
        POOL_CSV,
        &ActiveConfig::default().with_top_k(1),
    )
    .unwrap();
    assert_eq!(report.model, "mlp (JSON)");
    assert_eq!(report.selected_rows()[0].index, 1);

    // Binary bytes and garbage are clear errors.
    let err = active_model_bytes(b"MMT1....", POOL_CSV, &ActiveConfig::default()).unwrap_err();
    assert!(err.to_string().contains("active_model_path"), "{err}");
    assert!(active_model_bytes(b"nope", POOL_CSV, &ActiveConfig::default()).is_err());
}

#[test]
fn active_csv_and_config_errors() {
    let model = signal_model_file();

    // Disagreement on a single model.
    let err = active_model_file(
        &model,
        POOL_CSV,
        &ActiveConfig::default().with_strategy(Strategy::Disagreement),
    )
    .unwrap_err();
    assert!(err.to_string().contains("ensemble"), "{err}");

    // top_k beyond the pool / zero.
    let err =
        active_model_file(&model, POOL_CSV, &ActiveConfig::default().with_top_k(5)).unwrap_err();
    assert!(err.to_string().contains("exceeds the pool size 4"), "{err}");
    assert!(active_model_file(&model, POOL_CSV, &ActiveConfig::default().with_top_k(0)).is_err());

    // Missing feature column, non-numeric feature, ragged row,
    // header-only pool, duplicate header.
    let err = active_model_file(&model, "signal\n1.0\n", &ActiveConfig::default()).unwrap_err();
    assert!(err.to_string().contains("\"noise\" not found"), "{err}");
    let err =
        active_model_file(&model, "signal,noise\nabc,0.0\n", &ActiveConfig::default()).unwrap_err();
    assert!(err.to_string().contains("not a number"), "{err}");
    assert!(active_model_file(&model, "signal,noise\n1.0\n", &ActiveConfig::default()).is_err());
    assert!(active_model_file(&model, "signal,noise\n", &ActiveConfig::default()).is_err());
    assert!(
        active_model_file(&model, "signal,signal\n1.0,2.0\n", &ActiveConfig::default()).is_err()
    );

    // Score-column name collision is an error, not a duplicate column.
    let report = active_model_file(
        &model,
        "signal,noise,entropy\n0.0,0.0,x\n",
        &ActiveConfig::default(),
    )
    .unwrap();
    let err = report.selected_csv_with_scores().unwrap_err();
    assert!(err.to_string().contains("\"entropy\""), "{err}");
    // Plain selected CSV still works and preserves the column.
    assert_eq!(report.selected_csv(), "signal,noise,entropy\n0.0,0.0,x\n");
}

#[test]
fn active_regression_model_is_an_error() {
    let mlp = linear_mlp(&[&[1.5], &[0.0]]);
    let model = ModelFile {
        sizes: vec![2, 1],
        activation: Activation::Relu,
        classification: false,
        feature_names: names(&["signal", "noise"]),
        label_name: String::new(),
        class_names: Vec::new(),
        output_names: names(&["y"]),
        mean: vec![0.0, 0.0],
        std: vec![1.0, 1.0],
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.0,
        final_accuracy: None,
        params: mlp.params().to_vec(),
    };
    let err = active_model_file(&model, POOL_CSV, &ActiveConfig::default()).unwrap_err();
    assert!(err.to_string().contains("regression"), "{err}");
}

#[test]
fn active_quoted_fields_round_trip() {
    // Quoted id containing a comma and a quote survives parse ->
    // selected CSV re-quoting.
    let model = signal_model_file();
    let csv = "id,signal,noise,label\n\"x,\"\"y\"\"\",0.0,0.0,\nplain,3.0,0.0,\n";
    let report = active_model_file(&model, csv, &ActiveConfig::default().with_top_k(1)).unwrap();
    assert_eq!(report.selected_rows()[0].fields[0], "x,\"y\"");
    assert_eq!(
        report.selected_csv(),
        "id,signal,noise,label\n\"x,\"\"y\"\"\",0.0,0.0,\n"
    );
}
