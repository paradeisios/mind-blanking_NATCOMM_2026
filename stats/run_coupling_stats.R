#!/usr/bin/env Rscript
###################################################################
suppressMessages(library(tidyverse))
suppressMessages(library(argparse))
suppressMessages(library(emmeans))
suppressMessages(library(car))
suppressMessages(library(lme4))


source("./rutils/stats_helper.R")

###################################################################

bids.dir <- "/data/project/mb_monash/bids/derivatives/analysis/with_subcortical/"
distance.dir <- file.path(bids.dir, "distances")

###################################################################

# create a parser that will accept all the parameters of analysis
parser <- ArgumentParser()

parser$add_argument("--parcel", metavar = "parcel", type = "integer", nargs = "+",
    help = "Which parcellation to use")
parser$add_argument("--gs", metavar = "gs", type = "character", nargs = "+",
    help = "Whether to use data where global signal are regressed")
parser$add_argument("--fit", metavar = "fit", type = "character", nargs = "+",
    help = "Whether to use data where experimental events are regressed")
parser$add_argument("--state", metavar = "state", type = "character", nargs = "+",
    help = "Whether to mental or alert state")
parser$add_argument("--lag", metavar = "lag", type = "integer", nargs = "+",
    help = "Which lag to analyze")
parser$add_argument("--metric", metavar = "metric", type = "character",
    nargs = "+", help = "Which metric to analyze")
parser$add_argument("--cluster", metavar = "cluster", type = "integer",
    nargs = "+", help = "Which cluster to analyze")

args <- parser$parse_args()

parcel <- args$parcel
gs <- fix_parser(args$gs)
fit <- fix_parser(args$fit)
state <- args$state
lag <- args$lag
metric <- args$metric
cluster <- args$cluster

###################################################################

# time of onset to monitor when analysis begins
current_time <- format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
print(sprintf("[%s] Starting on %s state, metric=%s, cluster=%s lag=%s, fit=%s, gs=%s, parcel=%s across all ROI",
    current_time, state, metric, cluster, lag, fit, gs, parcel))
flush.console()

###################################################################

# load data and prepare them

pattern <- sprintf("distances_metric-%s_cluster-%s_parcel-%s_gs-%s_fit-events-%s",
    metric, cluster, parcel, gs, fit)
files <- list.files(path = distance.dir, pattern = pattern, recursive = TRUE,
    full.names = TRUE)
df <- read.csv(files, sep = "\t")
df$report <- sapply(strsplit(df[[state]], "_"), `[`, 1)
df$report <- ifelse(df$report == "NORECALL", "MINDBLANK", df$report)

###################################################################


for (ii in seq(cluster)) {

    tmp.df <- df %>%
        filter(centroid == sprintf("P%s", ii))  # slice only one patter
    tmp.df <- extend_events(tmp.df)  # extend report to last 6 preprobe TR
    tmp.df <- tmp.df %>%
        filter(state != "-1")  # filter report period

    formula <- sprintf("%s ~ state + (1|subj_ID)", metric)  # generate formula because you cannot pass the metric as is 
    glmm <- glmer(formula = formula, data = tmp.df, family = Gamma(link = "inverse"))  # fit model
    emm <- emmeans(glmm, "state", type = "response")  # get fdr corrected contrasts
    emm.cont <- contrast(emm, "pairwise", adjust = "fdr")  # get fdr corrected contrasts
    res <- summary(emm.cont, infer = c(TRUE, TRUE))  # format contrasts into dataframe with confint and pvals

    res$panov <- Anova(glmm)$`Pr(>Chisq)` * cluster  # get model pval

    out.name <- sprintf("results_distances-item-%s_metric-%s_cluster-%s_centroid-%s_parcel-%s_gs-%s_fit-events-%s_lag-%s.csv",
        state, metric, cluster, ii, parcel, gs, fit, lag)

    out.path <- file.path(distance.dir, sprintf("parcel_%s", parcel), sprintf("gs_%s",
        gs), sprintf("fit_events_%s", fit), "results")

    if (!dir.exists(out.path)) {
        dir.create(out.path, recursive = TRUE)
    }

    write.csv(res, file.path(out.path, out.name))
}