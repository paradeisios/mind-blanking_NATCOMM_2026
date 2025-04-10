#!/usr/bin/env Rscript

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-03-12
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

###################################################################
required_packages <- c("e1071", "rstatix", "rcompanion", "lme4", "buildmer", "emmeans", "car", "easystats", "tidyverse", "argparse")

# install missing packages
install_if_missing <- required_packages[!(required_packages %in% installed.packages()[, "Package"])]
if (length(install_if_missing)) {
  install.packages(install_if_missing)
}

# load
lapply(required_packages, library, character.only = TRUE)

source("rutils/stats_helper.R")
###################################################################

# create a parser that will accept all the parameters of analysis
parser <- ArgumentParser()

parser$add_argument("--parcel", metavar = "parcel", type = "integer", nargs = "+", help = "Which parcellation to use")
parser$add_argument("--remove-gs", metavar = "gs", type = "character", nargs = "+", help = "Whether to use data where global signal are regressed")
parser$add_argument("--remove-task", metavar = "fit", type = "character", nargs = "+", help = "Whether to use data where experimental events are regressed")
parser$add_argument("--lag", metavar = "lag", type = "integer", nargs = "+", help = "Which lag to analyze")

args <- parser$parse_args()

parcel <- args$parcel
regress.gs <- args$remove_gs
regress.task <- args$remove_task
lag <- args$lag

###################################################################
if (regress.gs == "y") {
  regress.gs <- "True"
} else {
  regress.gs <- "False"
}
if (regress.task == "y") {
  regress.task <- "True"
} else {
  regress.task <- "False"
}

n.roi <- parcel + 32
###################################################################
bids.dir <- "/data/project/mb_monash/bids/derivatives/"
gs.dir <- file.path(bids.dir, "analysis", "global_signal")
gs.results.dir <- file.path(gs.dir, "results")

if (!dir.exists(gs.results.dir)) {
  dir.create(gs.results.dir, recursive = TRUE)
}

###################################################################
gs.file.pattern <- sprintf("*_desc-regressGS-%s_regressTask-%s_nROI-%s_lag-%s_global-signal-amplitude.tsv", regress.gs, regress.task, n.roi, lag)
gs.file.list <- list.files(path = gs.dir, pattern = gs.file.pattern, recursive = TRUE, full.names = TRUE)
gs.df <- map_dfr(gs.file.list, read_tsv, show_col_types = FALSE)

gs.df |>
  filter(!(subj_id == "sub-207" & run_id == 4)) |> # bad run only 2 reports
  filter(!(subj_id == "sub-208" & run_id == 2)) |> # bad run only 2 reports
  mutate(
    subj_id = as.factor(subj_id),
    run_id = as.factor(run_id),
    mental = recode(mental, "MINDWANDER" = "OFFTASK", "NORECALL" = "MINDBLANK"),
    mental = factor(mental, levels = c("ONTASK", "OFFTASK", "MINDBLANK")),
    alert = factor(alert, levels = c("ExAlert", "Alert", "Sleepy", "ExSleepy")),
  ) -> gs.df

# create file to save dataframe
df.fname <- sprintf("dataframe_all-subjects_regressGS-%s_regressTask-%s_nROI-%s_lag-%s_gs.tsv", regress.gs, regress.task, n.roi, lag)
write.table(gs.df, file.path(gs.results.dir, df.fname), sep = "\t", row.names = FALSE)

###################################################################
gs.df |>
  group_by(mental) |>
  summarise(summary = list(describe_variable(global_signal_hilbert)), .groups = "drop") |>
  unnest_wider(summary) -> gs.mental.descriptive

df.fname <- sprintf("dataframe_all-subjects_regressGS-%s_regressTask-%s_nROI-%s_lag-%s_descriptive-mental-gs.tsv", regress.gs, regress.task, n.roi, lag)
write.table(gs.mental.descriptive, file.path(gs.results.dir, df.fname), sep = "\t", row.names = FALSE)

gs.df |>
  group_by(alert) |>
  summarise(summary = list(describe_variable(global_signal_hilbert)), .groups = "drop") |>
  unnest_wider(summary) -> gs.alert.descriptive

df.fname <- sprintf("dataframe_all-subjects_regressGS-%s_regressTask-%s_nROI-%s_lag-%s_descriptive-alert-gs.tsv", regress.gs, regress.task, n.roi, lag)
write.table(gs.alert.descriptive, file.path(gs.results.dir, df.fname), sep = "\t", row.names = FALSE)
###################################################################

maximal_formula <- global_signal_hilbert ~ mental * alert + (1 + mental * alert | subj_id) + (1 + mental * alert | run_id)
control <- glmerControl(optimizer = "optimx", optCtrl = list(method = "nlminb"))

m <- buildmer(
  formula = maximal_formula,
  family = Gamma(link = "inverse"),
  data = gs.df,
  buildmerControl = buildmerControl(
    direction = c("order", "backward"),
    ddf = "Satterthwaite",
    quiet = TRUE,
    calc.anova = TRUE,
    calc.summary = TRUE,
    args = list(control = control)
  )
)

print(formula(m@model))

###################################################################
# check if model contains random effects
if (length(findbars(formula(m@model))) > 0) {
  best.model <- glmer(
    formula = formula(m@model),
    family = Gamma(link = "inverse"),
    data = gs.df,
    control = control
  )
} else {
  best.model <- glm(
    formula = formula(m@model),
    family = Gamma(link = "inverse"),
    data = gs.df
  )
}
res <- data.frame(contrast = character(), estimate = double(), SE = double(), df = double(), asymp.LCL = double(), asymp.UCL = double(), z.ratio = double(), p.value = double())

if ("mental" %in% unlist(strsplit(paste(deparse(formula(best.model))), " "))) {
  emmeans(best.model, pairwise ~ mental, adjust = "fdr")$contrasts |>
    summary(infer = c(TRUE, TRUE)) |>
    as.data.frame() -> main_mental

  res <- rbind(res, main_mental)
}
if ("alert" %in% unlist(strsplit(paste(deparse(formula(best.model))), " "))) {
  emmeans(best.model, pairwise ~ alert, adjust = "fdr")$contrasts |>
    summary(infer = c(TRUE, TRUE)) |>
    as.data.frame() -> main_alert
  res <- rbind(res, main_alert)
}

parsed.model <- unlist(strsplit(deparse(formula(best.model)), " "))

if (("mental:alert" %in% parsed.model) | ("alert:mental" %in% parsed.model)) {
  emmeans(best.model, ~ alert * mental) |>
    pairs(simple = "each", combine = TRUE, adjust = "fdr") |>
    summary(infer = c(TRUE, TRUE)) |>
    as.data.frame() |>
    mutate(
      factor_type = if_else(mental != ".", mental, alert),
      contrast = str_c(factor_type, ":", contrast)
    ) |>
    select(-mental, -alert, -factor_type) -> interactions

  res <- rbind(res, interactions)
}
res$formula <- paste(deparse(formula(best.model)), collapse = "")

res.fname <- sprintf("results_regressGS-%s_regressTask-%s_nROI-%s_lag-%s_contrasts.tsv", regress.gs, regress.task, n.roi, lag)

write.table(res, file.path(gs.results.dir, res.fname), sep = "\t", row.names = FALSE)
