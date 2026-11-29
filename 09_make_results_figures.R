# ------------------------------------------------------------------
# 09_make_results_figures.R
# Compare preprocessing combinations using readable, split-aware plots.
# Run from the repository root after 08_preprocessing_comparison.R finishes.
# ------------------------------------------------------------------

required <- c("ggplot2", "dplyr", "tidyr", "iml", "caret")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
  stop("Install these packages before running: ", paste(missing, collapse = ", "))
}

validation_file <- file.path("output", "tables", "preprocessing_comparison_validation.csv")
test_file <- file.path("output", "tables", "preprocessing_comparison_test.csv")
validation_predictions_file <- file.path("output", "tables", "preprocessing_comparison_validation_predictions.csv")
age_results_path <- file.path("output", "tables", "preprocessing_comparison_test_by_age.csv")
figure_dir <- file.path("figures", "results")
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)

required_columns <- c("Model", "Feature_Selection", "Resampling", "Accuracy", "Precision", "F1", "AUROC", "Recall", "Specificity")
for (path in c(validation_file, test_file)) {
  if (!file.exists(path)) stop("Missing results file: ", path,
                               ". Run 08_preprocessing_comparison.R first and keep its CSV outputs.")
}

validation <- read.csv(validation_file, check.names = FALSE)
test <- read.csv(test_file, check.names = FALSE)
for (label in c("validation", "test")) {
  x <- get(label)
  absent <- setdiff(required_columns, names(x))
  if (length(absent)) stop(label, " results are missing columns: ", paste(absent, collapse = ", "))
}

resampling_order <- c("None", "ROSE", "SMOTE", "Random_oversampling")
feature_order <- c("All_features", "RFE", "ANOVA")
model_order <- c("Logistic_Regression", "Random_Forest", "SVM", "XGBoost", "LightGBM")
display_models <- c("Logistic regression", "Random forest", "SVM", "XGBoost", "LightGBM")

prepare_results <- function(data, split_name) {
  data |>
    dplyr::mutate(
      Model = factor(Model, levels = model_order),
      Feature_Selection = factor(Feature_Selection, levels = feature_order),
      Resampling = factor(Resampling, levels = resampling_order),
      Split = split_name
    ) |>
    dplyr::filter(!is.na(Model), !is.na(Feature_Selection), !is.na(Resampling))
}

results <- dplyr::bind_rows(
  prepare_results(validation, "Validation"),
  prepare_results(test, "Held-out test")
) |>
  dplyr::mutate(
    Model_Label = factor(as.character(Model), levels = model_order, labels = display_models),
    Feature_Label = factor(as.character(Feature_Selection), levels = feature_order,
                           labels = c("All features", "RFE", "ANOVA")),
    Resampling_Label = factor(as.character(Resampling), levels = resampling_order,
                              labels = c("None", "ROSE", "SMOTE", "Random oversampling")),
    Split = factor(Split, levels = c("Validation", "Held-out test"))
  )

# Select the single combination by validation F1, using AUROC only to break
# exact F1 ties. This identity is marked on each validation heatmap below.
winner <- validation |>
  dplyr::arrange(dplyr::desc(F1), dplyr::desc(AUROC)) |>
  dplyr::slice_head(n = 1L)

# GRAPH 1 (three metrics): These validation-only tile grids compare every
# model/feature-selection/resampling combination in one view. Read across a
# model to compare resampling choices, and down a column to compare feature
# selection. F1 is the ranking metric; recall and AUROC give context. The orange
# outline marks the validation winner. Held-out test scores are not used here.
save_comparison_plot <- function(metric) {
  plot_data <- results |>
    dplyr::mutate(Score = .data[[metric]]) |>
    dplyr::filter(Split == "Validation", is.finite(Score))
  
  plot_data <- plot_data |>
    dplyr::mutate(Is_Winner = Model == winner$Model[1] &
                    Feature_Selection == winner$Feature_Selection[1] &
                    Resampling == winner$Resampling[1])
  
  p <- ggplot2::ggplot(plot_data,
                       ggplot2::aes(x = Resampling_Label, y = Feature_Label, fill = Score)) +
    ggplot2::geom_tile(color = "white", linewidth = 1.1) +
    ggplot2::geom_tile(data = dplyr::filter(plot_data, Is_Winner),
                       ggplot2::aes(x = Resampling_Label, y = Feature_Label), inherit.aes = FALSE,
                       fill = NA, color = "#D55E00", linewidth = 1.5) +
    ggplot2::geom_text(ggplot2::aes(label = sprintf("%.2f", Score)),
                       color = "#18212B", size = 3.2, fontface = "bold") +
    ggplot2::facet_wrap(~Model_Label, nrow = 1) +
    ggplot2::scale_fill_gradient(
      low = "#F2F5F8", high = "#167D8D", limits = c(0, 1),
      breaks = seq(0, 1, by = 0.2), name = metric
    ) +
    ggplot2::labs(
      title = paste("How preprocessing choices compare:", metric),
      subtitle = "Darker tiles score higher. Orange outline = validation-selected combination.",
      x = "Resampling method", y = "Feature selection",
      caption = "Validation scores compare combinations and guide selection. Held-out test results are reported for the selected combination only."
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(
      panel.grid.minor = ggplot2::element_blank(),
      panel.grid = ggplot2::element_blank(),
      strip.text = ggplot2::element_text(face = "bold", size = 9.5),
      strip.background = ggplot2::element_rect(fill = "grey94", color = NA),
      axis.text.x = ggplot2::element_text(size = 8.5, angle = 25, hjust = 1),
      axis.text.y = ggplot2::element_text(size = 9),
      axis.title = ggplot2::element_text(face = "bold"),
      legend.position = "bottom",
      plot.title = ggplot2::element_text(face = "bold", size = 15),
      plot.subtitle = ggplot2::element_text(color = "grey30"),
      plot.caption = ggplot2::element_text(color = "grey35", hjust = 0),
      panel.spacing = grid::unit(0.8, "lines")
    )
  
  stem <- paste0("combination_comparison_", tolower(metric))
  ggplot2::ggsave(file.path(figure_dir, paste0(stem, ".png")), p,
                  width = 13, height = 6.5, dpi = 300, bg = "white")
  ggplot2::ggsave(file.path(figure_dir, paste0(stem, ".pdf")), p,
                  width = 13, height = 6.5, bg = "white")
}

# F1 is the selection metric. AUROC and Recall provide complementary views.
for (metric in c("F1", "AUROC", "Recall")) save_comparison_plot(metric)

# GRAPH 2: Rank the top ten combinations using validation F1. AUROC breaks
# exact F1 ties; held-out test results do not affect the ordering. The zoomed
# axis makes small gaps visible, so read the printed values as well as distance.
# Names are retained in the plot data below for joining to validation curves.
top_validation <- validation |>
  dplyr::arrange(dplyr::desc(F1), dplyr::desc(AUROC)) |>
  dplyr::slice_head(n = 10L) |>
  dplyr::mutate(
    Combination = paste(
      dplyr::recode(Model, Logistic_Regression = "Logistic regression",
                    Random_Forest = "Random forest"),
      dplyr::recode(Feature_Selection, All_features = "All features"),
      dplyr::recode(Resampling, Random_oversampling = "Random oversampling"),
      sep = " | "
    ),
    Validation_F1 = F1
  ) |>
  dplyr::select(Model, Feature_Selection, Resampling, Combination, Validation_F1)

top_validation <- top_validation |>
  dplyr::mutate(Combination = factor(Combination, levels = rev(Combination)))

f1_limits <- range(top_validation$Validation_F1, na.rm = TRUE)
f1_padding <- max(diff(f1_limits) * 0.15, 0.01)
ranked_f1_plot <- ggplot2::ggplot(
  top_validation,
  ggplot2::aes(x = Validation_F1, y = Combination)
) +
  ggplot2::geom_point(color = "#0072B2", size = 3) +
  ggplot2::geom_text(ggplot2::aes(label = sprintf("%.3f", Validation_F1)),
                     hjust = -0.35, size = 3) +
  ggplot2::coord_cartesian(
    xlim = c(f1_limits[1] - f1_padding, f1_limits[2] + f1_padding)
  ) +
  ggplot2::labs(
    title = "Top 10 combinations by validation F1",
    subtitle = "Only validation scores determine this ranking.",
    x = "F1-score (axis zoomed to show differences)",
    y = NULL,
    caption = "The held-out test set is used only to report performance for the selected combination."
  ) +
  ggplot2::theme_minimal(base_size = 10) +
  ggplot2::theme(
    panel.grid.minor = ggplot2::element_blank(),
    panel.grid.major.y = ggplot2::element_blank(),
    axis.text.y = ggplot2::element_text(size = 8),
    plot.title = ggplot2::element_text(face = "bold")
  )

ggplot2::ggsave(
  file.path(figure_dir, "top10_validation_ranked_f1.png"),
  ranked_f1_plot,
  width = 10,
  height = 6,
  dpi = 300,
  bg = "white"
)
ggplot2::ggsave(
  file.path(figure_dir, "top10_validation_ranked_f1.pdf"),
  ranked_f1_plot,
  width = 10,
  height = 6,
  bg = "white"
)

# GRAPH 3: Precision-recall curves show the trade-off across probability
# thresholds for the five highest validation-F1 combinations. This complements
# the fixed 0.50-threshold F1 ranking and is useful with an imbalanced outcome.
# The dashed baseline is the CVD prevalence in the validation set. Curves use
# validation probabilities only; they are not an additional test-set estimate.
if (!file.exists(validation_predictions_file)) {
  stop("Missing validation probability file: ", validation_predictions_file,
       ". Rerun 08_preprocessing_comparison.R to create it.")
}
validation_predictions <- read.csv(validation_predictions_file, check.names = FALSE)
prediction_columns <- c("Model", "Feature_Selection", "Resampling", "Truth", "Probability")
if (length(setdiff(prediction_columns, names(validation_predictions)))) {
  stop("Validation predictions file is missing required columns: ",
       paste(setdiff(prediction_columns, names(validation_predictions)), collapse = ", "))
}
top_keys <- top_validation |>
  dplyr::mutate(Combination = as.character(Combination))
pr_data <- validation_predictions |>
  dplyr::inner_join(top_keys, by = c("Model", "Feature_Selection", "Resampling")) |>
  dplyr::group_by(Combination) |>
  dplyr::arrange(dplyr::desc(Probability), .by_group = TRUE) |>
  dplyr::mutate(
    True_Positive = cumsum(Truth == 1),
    False_Positive = cumsum(Truth == 0),
    Recall = True_Positive / sum(Truth == 1),
    Precision = True_Positive / (True_Positive + False_Positive)
  ) |>
  dplyr::ungroup()
validation_prevalence <- mean(validation_predictions$Truth == 1)
pr_plot <- ggplot2::ggplot(pr_data,
                           ggplot2::aes(x = Recall, y = Precision, color = Combination, group = Combination)) +
  ggplot2::geom_hline(yintercept = validation_prevalence, linetype = "dashed",
                      color = "grey45", linewidth = 0.6) +
  ggplot2::geom_step(direction = "vh", linewidth = 0.8, alpha = 0.9) +
  ggplot2::scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  ggplot2::scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  ggplot2::labs(title = "Precision-recall trade-off for the top five combinations",
                subtitle = "Validation predictions across probability thresholds; dashed line = CVD prevalence",
                x = "Recall (CVD cases detected)", y = "Precision (predicted CVD cases that are CVD)",
                color = "Combination",
                caption = "Curves use validation data only. The reported F1 ranking uses a 0.50 probability cutoff.") +
  ggplot2::theme_minimal(base_size = 10) +
  ggplot2::theme(panel.grid.minor = ggplot2::element_blank(),
                 legend.position = "bottom", legend.text = ggplot2::element_text(size = 7),
                 plot.title = ggplot2::element_text(face = "bold"))
ggplot2::ggsave(file.path(figure_dir, "validation_pr_curves_top5.png"),
                pr_plot, width = 11, height = 7, dpi = 300, bg = "white")
ggplot2::ggsave(file.path(figure_dir, "validation_pr_curves_top5.pdf"),
                pr_plot, width = 11, height = 7, bg = "white")

# GRAPH 4: Show how resampling changes validation F1 relative to no resampling.
# Each point is matched to the same model and feature-selection approach; zero
# means no change, positive means higher F1, and negative means lower F1.
baseline_f1 <- validation |>
  dplyr::filter(Resampling == "None") |>
  dplyr::select(Model, Feature_Selection, Baseline_F1 = F1)

resampling_delta <- validation |>
  dplyr::filter(Resampling != "None") |>
  dplyr::left_join(baseline_f1, by = c("Model", "Feature_Selection")) |>
  dplyr::mutate(
    Delta_F1 = F1 - Baseline_F1,
    Model_Label = factor(Model, levels = model_order, labels = display_models),
    Feature_Label = factor(Feature_Selection, levels = feature_order,
                           labels = c("All features", "RFE", "ANOVA")),
    Resampling_Label = factor(Resampling,
                              levels = c("ROSE", "SMOTE", "Random_oversampling"),
                              labels = c("ROSE", "SMOTE", "Random oversampling")),
    Combination = paste(Feature_Label, Resampling_Label, sep = " · "),
    Combination = factor(Combination, levels = rev(unique(Combination)))
  )

delta_plot <- ggplot2::ggplot(
  resampling_delta,
  ggplot2::aes(x = Delta_F1, y = Combination, color = Feature_Label)
) +
  ggplot2::geom_vline(xintercept = 0, color = "grey55", linewidth = 0.5) +
  ggplot2::geom_point(size = 2.5) +
  ggplot2::facet_wrap(~Model_Label, ncol = 1) +
  ggplot2::scale_color_manual(values = c(
    "All features" = "#0072B2", "RFE" = "#D55E00", "ANOVA" = "#009E73"
  ), name = "Feature selection") +
  ggplot2::labs(
    title = "Change in validation F1 after resampling",
    subtitle = "Each point is compared with the same model and feature-selection method without resampling.",
    x = "Change in F1 (resampled minus none)", y = NULL,
    caption = "Positive values indicate an F1 improvement over no resampling."
  ) +
  ggplot2::theme_minimal(base_size = 10) +
  ggplot2::theme(
    panel.grid.minor = ggplot2::element_blank(),
    panel.grid.major.y = ggplot2::element_blank(),
    strip.text = ggplot2::element_text(face = "bold", hjust = 0),
    strip.background = ggplot2::element_rect(fill = "grey94", color = NA),
    axis.text.y = ggplot2::element_text(size = 8),
    legend.position = "bottom",
    plot.title = ggplot2::element_text(face = "bold")
  )

ggplot2::ggsave(file.path(figure_dir, "validation_f1_change_vs_none.png"),
                delta_plot, width = 10, height = 11, dpi = 300, bg = "white")
ggplot2::ggsave(file.path(figure_dir, "validation_f1_change_vs_none.pdf"),
                delta_plot, width = 10, height = 11, bg = "white")

# GRAPH 5: Report several complementary metrics for the one combination chosen
# on validation F1 (AUROC breaks exact ties). These held-out test metrics are
# final descriptive estimates, not another ranking of the 60 combinations.
winner_test <- test |>
  dplyr::inner_join(
    winner |> dplyr::select(Model, Feature_Selection, Resampling),
    by = c("Model", "Feature_Selection", "Resampling")
  )

scorecard_data <- winner_test |>
  dplyr::select(Accuracy, Precision, Recall, F1, AUROC) |>
  tidyr::pivot_longer(dplyr::everything(), names_to = "Metric", values_to = "Score") |>
  dplyr::mutate(Metric = factor(Metric, levels = c("Recall", "Precision", "F1", "AUROC", "Accuracy")))

scorecard_plot <- ggplot2::ggplot(scorecard_data,
                                  ggplot2::aes(x = Score, y = Metric)) +
  ggplot2::geom_segment(ggplot2::aes(x = 0, xend = Score, yend = Metric),
                        color = "#B8C5CC", linewidth = 2) +
  ggplot2::geom_point(color = "#167D8D", size = 4) +
  ggplot2::geom_text(ggplot2::aes(label = sprintf("%.3f", Score)),
                     hjust = -0.35, size = 3.5) +
  ggplot2::scale_x_continuous(limits = c(0, 1.08), breaks = seq(0, 1, 0.2)) +
  ggplot2::labs(
    title = "Held-out test performance of the selected model",
    subtitle = paste(winner$Model[1], "+", winner$Feature_Selection[1], "+", winner$Resampling[1]),
    x = "Score", y = NULL,
    caption = "Selected using validation F1. CVD (y = 1) is positive; threshold-based metrics use cutoff 0.50."
  ) +
  ggplot2::theme_minimal(base_size = 11) +
  ggplot2::theme(
    panel.grid.minor = ggplot2::element_blank(),
    panel.grid.major.y = ggplot2::element_blank(),
    plot.title = ggplot2::element_text(face = "bold")
  )

ggplot2::ggsave(file.path(figure_dir, "selected_model_test_scorecard.png"),
                scorecard_plot, width = 8, height = 4.5, dpi = 300, bg = "white")
ggplot2::ggsave(file.path(figure_dir, "selected_model_test_scorecard.pdf"),
                scorecard_plot, width = 8, height = 4.5, bg = "white")

# GRAPH 6: Compare the selected model across age groups on held-out test data.
# Separate vertical scales keep differences visible, so compare age groups
# within a metric panel rather than comparing heights across different panels.
if (file.exists(age_results_path)) {
  age <- read.csv(age_results_path, check.names = FALSE)
  if (all(c("Age_Group", required_columns) %in% names(age))) {
    if (!"Validation_Rank" %in% names(test)) {
      stop("Test results need Validation_Rank to identify the validation-selected combination.")
    }
    winner <- test |>
      dplyr::filter(Validation_Rank == min(Validation_Rank, na.rm = TRUE)) |>
      dplyr::transmute(Model = as.character(Model),
                       Feature_Selection = as.character(Feature_Selection),
                       Resampling = as.character(Resampling)) |>
      dplyr::distinct()
    age_winner <- age |>
      dplyr::mutate(Model = as.character(Model),
                    Feature_Selection = as.character(Feature_Selection),
                    Resampling = as.character(Resampling)) |>
      dplyr::inner_join(winner,
                        by = c("Model", "Feature_Selection", "Resampling"))
    
    # Recreate only the stratified split to add group sizes without rerunning
    # the expensive model fitting and RFE steps in script 08.
    age_counts <- NULL
    if (file.exists("data_clean.csv")) {
      age_source <- read.csv("data_clean.csv", check.names = TRUE)
      age_source <- age_source[complete.cases(age_source), , drop = FALSE]
      if (all(c("y", "Age") %in% names(age_source))) {
        age_source$y <- factor(age_source$y, levels = c(0, 1))
        set.seed(232)
        train_idx <- caret::createDataPartition(age_source$y, p = 0.60, list = FALSE)
        remainder <- age_source[-train_idx, , drop = FALSE]
        set.seed(233)
        valid_idx <- caret::createDataPartition(remainder$y, p = 0.50, list = FALSE)
        test_age <- remainder[-valid_idx, , drop = FALSE]
        age_group_counts <- cut(
          test_age$Age,
          breaks = c(-Inf, 39, 59, Inf),
          labels = c("18-39", "40-59", "60+"),
          right = TRUE
        )
        age_levels <- levels(age_group_counts)
        age_counts <- data.frame(
          Age_Group = age_levels,
          N = as.integer(table(age_group_counts)[age_levels]),
          CVD_Positive = vapply(age_levels, function(group) {
            sum(test_age$y[age_group_counts == group] == "1")
          }, integer(1))
        )
        age_winner <- age_winner |>
          dplyr::left_join(age_counts, by = "Age_Group")
      }
    }
    
    if (nrow(age_winner)) {
      age_winner <- age_winner |>
        dplyr::mutate(Age_Group = factor(Age_Group, levels = c("18-39", "40-59", "60+")))
      if (all(c("N", "CVD_Positive") %in% names(age_winner))) {
        age_winner <- age_winner |>
          dplyr::mutate(Age_Label = paste0(
            Age_Group, "\nN=", N, ", CVD+=", CVD_Positive
          ))
      } else {
        age_winner <- age_winner |>
          dplyr::mutate(Age_Label = as.character(Age_Group))
      }
      age_winner$Age_Label <- factor(age_winner$Age_Label,
                                     levels = unique(age_winner$Age_Label))
      age_long <- age_winner |>
        tidyr::pivot_longer(cols = c("F1", "Recall", "AUROC"),
                            names_to = "Metric", values_to = "Score")
      age_plot <- ggplot2::ggplot(age_long,
                                  ggplot2::aes(x = Age_Label, y = Score, group = Metric)) +
        ggplot2::geom_line(color = "#0072B2", linewidth = 0.7) +
        ggplot2::geom_point(color = "#0072B2", size = 2.8) +
        ggplot2::geom_text(ggplot2::aes(label = sprintf("%.2f", Score)),
                           vjust = -0.8, size = 3.5) +
        ggplot2::facet_wrap(~Metric, nrow = 1, scales = "free_y") +
        ggplot2::labs(
          title = "Held-out test performance by age group",
          subtitle = paste("Validation-selected combination:",
                           as.character(winner$Model[1]), "+",
                           as.character(winner$Feature_Selection[1]), "+",
                           as.character(winner$Resampling[1])),
          x = "Age group", y = "Score",
          caption = "Selected using validation F1. Age-group sample sizes and CVD-positive counts are shown when available."
        ) +
        ggplot2::theme_minimal(base_size = 11) +
        ggplot2::theme(panel.grid.minor = ggplot2::element_blank(),
                       plot.title = ggplot2::element_text(face = "bold"),
                       strip.text = ggplot2::element_text(face = "bold"))
      ggplot2::ggsave(file.path(figure_dir, "test_age_group_metrics_selected_model.png"),
                      age_plot, width = 9, height = 4.5, dpi = 300, bg = "white")
      ggplot2::ggsave(file.path(figure_dir, "test_age_group_metrics_selected_model.pdf"),
                      age_plot, width = 9, height = 4.5, bg = "white")
    } else {
      warning("No age-group rows matched the validation-selected combination; age figure was skipped.")
    }
  } else {
    warning("Age results are missing expected columns; age figure was skipped.")
  }
}

# GRAPH 7: Explain predictions from the validation-selected model using an
# approximate, model-agnostic SHAP summary on sampled held-out cases. Horizontal
# position is the effect on predicted CVD probability (right raises it, left
# lowers it); color shows low-to-high feature values. Point spread shows how
# effects vary across sampled people. These values are approximate Monte Carlo
# estimates, and feature value colors are scaled within each feature for display.
shap_bundle_path <- file.path(
  "output", "models", "preprocessing_best_model_for_shap.rds"
)
if (file.exists(shap_bundle_path)) {
  shap_bundle <- readRDS(shap_bundle_path)
  predict_positive_probability <- function(object, newdata) {
    if (shap_bundle$model_name == "Logistic_Regression") {
      return(as.numeric(stats::predict(object, newdata = newdata, type = "response")))
    }
    if (shap_bundle$model_name == "Random_Forest") {
      return(as.numeric(stats::predict(object, newdata = newdata, type = "prob")[, "1"]))
    }
    if (shap_bundle$model_name == "SVM") {
      prediction <- stats::predict(object, newdata = newdata, probability = TRUE)
      return(as.numeric(attr(prediction, "probabilities")[, "1"]))
    }
    x <- as.matrix(newdata)
    if (shap_bundle$model_name == "XGBoost") {
      return(as.numeric(stats::predict(object, xgboost::xgb.DMatrix(x))))
    }
    if (shap_bundle$model_name == "LightGBM") {
      return(as.numeric(stats::predict(object, x)))
    }
    stop("Unsupported model in SHAP bundle: ", shap_bundle$model_name)
  }
  
  # iml computes model-agnostic Shapley values, so the same code supports all
  # five candidate model types. Limit the Monte Carlo summary workload while
  # keeping a reproducible sample of held-out cases.
  set.seed(904)
  explain_n <- min(40L, nrow(shap_bundle$explain))
  explain_rows <- sample(seq_len(nrow(shap_bundle$explain)), explain_n)
  explain_sample <- shap_bundle$explain[explain_rows, , drop = FALSE]
  shap_predictor <- iml::Predictor$new(
    model = shap_bundle$model,
    data = shap_bundle$background,
    predict.function = function(model, newdata) {
      predict_positive_probability(model, newdata)
    }
  )
  shap_long <- dplyr::bind_rows(lapply(seq_len(nrow(explain_sample)), function(i) {
    shapley <- iml::Shapley$new(
      predictor = shap_predictor,
      x.interest = explain_sample[i, , drop = FALSE],
      sample.size = 40
    )
    case_result <- shapley$results
    data.frame(
      .case = i,
      Feature = case_result$feature,
      SHAP = case_result$phi,
      Feature_Value = as.numeric(
        explain_sample[i, case_result$feature, drop = TRUE]
      )
    )
  })) |>
    dplyr::group_by(Feature) |>
    dplyr::mutate(
      Mean_Absolute_SHAP = mean(abs(SHAP), na.rm = TRUE),
      Feature_Value_Scaled = if (max(Feature_Value, na.rm = TRUE) ==
                                 min(Feature_Value, na.rm = TRUE)) {
        0.5
      } else {
        (Feature_Value - min(Feature_Value, na.rm = TRUE)) /
          (max(Feature_Value, na.rm = TRUE) - min(Feature_Value, na.rm = TRUE))
      }
    ) |>
    dplyr::ungroup()
  
  top_features <- shap_long |>
    dplyr::distinct(Feature, Mean_Absolute_SHAP) |>
    dplyr::arrange(dplyr::desc(Mean_Absolute_SHAP)) |>
    dplyr::slice_head(n = 15L) |>
    dplyr::pull(Feature)
  
  shap_plot_data <- shap_long |>
    dplyr::filter(Feature %in% top_features) |>
    dplyr::mutate(Feature = factor(Feature, levels = rev(top_features)))
  
  shap_plot <- ggplot2::ggplot(
    shap_plot_data,
    ggplot2::aes(x = SHAP, y = Feature, color = Feature_Value_Scaled)
  ) +
    ggplot2::geom_vline(xintercept = 0, color = "grey55", linewidth = 0.4) +
    ggplot2::geom_point(
      position = ggplot2::position_jitter(height = 0.16, width = 0),
      alpha = 0.65,
      size = 1.7
    ) +
    ggplot2::scale_color_gradient(
      low = "#2166AC",
      high = "#B2182B",
      name = "Feature value",
      breaks = c(0, 1),
      labels = c("Low", "High")
    ) +
    ggplot2::labs(
      title = "SHAP interpretation of the validation-selected model",
      subtitle = paste(
        shap_bundle$model_name, "+",
        shap_bundle$feature_selection, "+",
        shap_bundle$resampling,
        "(validation rank", shap_bundle$validation_rank, ")"
      ),
      x = "SHAP value (effect on predicted probability of CVD)",
      y = NULL,
      caption = paste(
        "Each point is a sampled held-out test case; positive SHAP values increase",
        "the model's predicted probability relative to its baseline. Values are approximate."
      )
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(
      panel.grid.minor = ggplot2::element_blank(),
      plot.title = ggplot2::element_text(face = "bold")
    )
  
  ggplot2::ggsave(
    file.path(figure_dir, "test_shap_summary_best_model.png"),
    shap_plot,
    width = 9,
    height = 7,
    dpi = 300,
    bg = "white"
  )
  ggplot2::ggsave(
    file.path(figure_dir, "test_shap_summary_best_model.pdf"),
    shap_plot,
    width = 9,
    height = 7,
    bg = "white"
  )
} else {
  message(
    "No SHAP model bundle found. Run 08_preprocessing_comparison.R first; ",
    "it saves the validation-selected fitted model for 09."
  )
}

cat("Comparison figures saved under", figure_dir, "\n")