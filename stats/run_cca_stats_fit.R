#!/usr/bin/env Rscript
###################################################################

suppressMessages(library(argparse))
library(tidyverse)
library(ggplot2)
library(mixOmics)
library(CCP)
library(lme4)
library(lmerTest)
library(emmeans)

set.seed(2024)
source('./rutils/stats_helper.R')

set.seed(2024)
###################################################################

# create a parser that will accept all the parameters of analysis
parser <- ArgumentParser()

parser$add_argument("--parcel", metavar = "parcel", type = "integer", nargs = "+",
    help = "Which parcellation to use")
parser$add_argument("--gs", metavar = "gs", type = "character", nargs = "+",
    help = "Whether to use data where global signal are regressed")
parser$add_argument("--fit", metavar = "fit", type = "character", nargs = "+",
    help = "Whether to use data where experimental events are regressed")
parser$add_argument("--metric", metavar = "metric", type = "character",
    nargs = "+", help = "Which clustering metric to use")
parser$add_argument("--cluster", metavar = "cluster", type = "integer",
    nargs = "+", help = "Which clustering centroid to use")
parser$add_argument("--sw", metavar = "sw-metric", type = "character",
    nargs = "+", help = "Which slow wave marker to use")
parser$add_argument("--lag", metavar = "lag", type = "integer",
    nargs = "+", help = "Which lag to use")

args <- parser$parse_args()

parcel <- args$parcel
gs <- fix_parser(args$gs)
fit <- fix_parser(args$fit)
metric <- args$metric
cluster <- args$cluster
sw_metric <- args$sw
lag <- args$lag

nSimulations <- 5000
###################################################################

current_time <- format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
print(sprintf("[%s] Starting on SW marker %s, Metric %s, Cluster %s, Fit=%s, gs=%s, Parcel=%s",
    current_time, sw_metric, metric, cluster, fit, gs, parcel))

###################################################################

nSimulations <- 5000
###################################################################
# create how features of Regularized Canonical Correlation Analysis (RCC)
bids.dir <- "/data/project/mb_monash/bids/"

cca.dir <- file.path(bids.dir, 
                    "derivatives", 
                    "archive", 
                    "analysis", 
                    "with_subcortical", 
                    "cca")

cca.file <- file.path(cca.dir, 
                      "dataframes", 
                      sprintf("fmri-eeg_imputed_per-trial_metric-%s_cluster-%s_parcel-%s_gs-%s_fit-events-%s_lag-%s_10s.csv",
                              metric, cluster, parcel, gs, fit, lag))

cca.df <- read.csv(cca.file)


# X features are all slow wave features, Y features are all pattern distances
X <- cca.df[, grep(sprintf("^EEG_.*_%s", sw_metric), colnames(cca.df),
    value = TRUE)]
Y <- cca.df[, paste0("P", 1:cluster)]

###################################################################
# FIT RCC

# hyper parameter tuning using 10-fold cross validations
rcc.opt.params <- tune.rcc(X, 
                           Y, 
                           grid1 = 10^seq(-10, 10, by = 1), 
                           grid2 = 10^seq(-10,10, by = 1), 
                           validation = "Mfold", 
                           folds = 10, 
                           plot = FALSE)

if (length(rcc.opt.params$opt.lambda1) > 1){
    l1 <- rcc.opt.params$opt.lambda1[1]
} else {
    l1 <- rcc.opt.params$opt.lambda1
}
if (length(rcc.opt.params$opt.lambda2) > 1){
    l2 <- rcc.opt.params$opt.lambda2[1]
} else {
    l2 <- rcc.opt.params$opt.lambda2
}


# fit RCC
rcc_fit <- rcc(X = X, 
               Y = Y, 
               ncomp = cluster, 
               lambda1 = l1,
               lambda2 = l2)

# permutation for significance
permutations <- matrix(0, nrow = nSimulations, ncol = cluster)

print("Starting permutation")

# for every permutation, shuffle Y rows, fit a new RCC and extract correlation 
for (simul in seq(nSimulations)) {

    if (simul %% 100 == 0) {print(simul)}

    # shuffle Y rows
    permY <- Y[sample(nrow(Y)), ]
    # fit a new RCC with permuted Y 
    rcc_perm_fit <- rcc(X = X, Y = permY, ncomp = cluster, lambda1 = l1, lambda2 = l2)
    # extract correlations
    permutations[simul, ] <- rcc_perm_fit$cor
}

# extract p values from empirical distribution
p.vals <- sapply(1:cluster, function(i) {
    mean(rcc_fit$cor[i] < permutations[, i])
})
p.vals.fdr <- p.adjust(p.vals, method = "fdr")

###################################################################
# Format output so that it is clean and easy to output
rcc.correlations <- rcc_fit$cor
rcc.correlations.pvals <- p.vals.fdr
rcc.correlations.perms <- permutations
rcc.X.canonical <- as.matrix(X) %*% as.matrix(rcc_fit$loadings$X)
rcc.Y.canonical <- as.matrix(Y) %*% as.matrix(rcc_fit$loadings$Y)
rcc.X.loadings <- cor(X, rcc.X.canonical)
rcc.Y.loadings <- cor(Y, rcc.Y.canonical)

# Save RCC results

# Define the output file name
out_fname <- file.path(cca.dir, "results", sprintf("results-rcc_sw-metric-%s_metric-%s_cluster-%s_parcel-%s_gs-%s_fit-events-%s_lag-%s_10s.RData",
    sw_metric, metric, cluster, parcel, gs, fit, lag))

# Save the objects
save(rcc.correlations, 
     rcc.correlations.perms,
     rcc.correlations.pvals,
     rcc.X.canonical, 
     rcc.Y.canonical, 
     rcc.X.loadings,
     rcc.Y.loadings, 
     file = out_fname)