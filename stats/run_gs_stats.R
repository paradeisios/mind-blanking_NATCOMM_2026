#!/usr/bin/env Rscript
###################################################################
suppressMessages(library(tidyverse))
suppressMessages(library(argparse))
suppressMessages(library(emmeans))
suppressMessages(library(car))
suppressMessages(library(lme4))

source("./rutils/stats_helper.R")

###################################################################

bids.dir <- "/data/project/mb_monash/bids/derivatives/analysis/with_subcortical/global_signal/"

###################################################################

# create a parser that will accept all the parameters of analysis
parser <- ArgumentParser()

parser$add_argument("--parcel", metavar = "parcel",
    type = "integer", nargs = "+", help = "Which parcellation to use")
parser$add_argument("--gs", metavar = "gs", type = "character",
    nargs = "+", help = "Whether to use data where global signal are regressed")
parser$add_argument("--fit", metavar = "fit", type = "character",
    nargs = "+", help = "Whether to use data where experimental events are regressed")
parser$add_argument("--state", metavar = "state", type = "character",
    nargs = "+", help = "Whether to mental or alert state")
parser$add_argument("--lag", metavar = "lag", type = "integer",
    nargs = "+", help = "Which lag to analyze")

args <- parser$parse_args()

parcel <- args$parcel
gs <- fix_parser(args$gs)
fit <- fix_parser(args$fit)
state <- args$state
lag <- args$lag

###################################################################

# begin analyzing item ~ state 

# time of onset to monitor when analysis begins
current_time <- format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
print(sprintf("[%s] Starting on %s state lag %s, fit=%s, gs=%s, parcel=%s across all ROI",
    current_time, state, lag, fit, gs, parcel))
flush.console()

# load data
pattern <- sprintf("sub-.*_run-.*_amp-per-%s_parcel-%s_gs-%s_fit-events-%s",
    state, parcel, gs, fit)
files <- list.files(path = bids.dir, pattern = pattern,
    recursive = TRUE, full.names = TRUE)
df <- lapply(files, read.csv) %>%
    do.call(rbind, .)

# clean data a bit
df$report <- ifelse(df$report == "NORECALL", "MINDBLANK",
    df$report)
df <- extend_events(df, how_many = 6, lag = lag, extend = 0)

df %>% 
    filter(!(subj_ID == 'sub-208' & run_ID == 2)) %>%
    mutate(run = if_else(subj_ID == 'sub-207' & run_ID == 22, 4, run_ID),
           subj_ID = as.factor(subj_ID),
           run_ID = as.factor(run_ID)
           ) %>%
    filter(state != '-1')-> df 


# run glm
glmm <- glmer(global_signal_amplitude ~ state + (1 | subj_ID), 
                data = df, family = Gamma(link = "inverse"))

# extract contrasts
emm <- emmeans(glmm, "state", type = "response")
emm.cont <- contrast(emm, "pairwise", adjust = "fdr")
res <- summary(emm.cont, infer = c(TRUE, TRUE))
res$panov <- Anova(glmm)$`Pr(>Chisq)`

# create file to save data
out.name <- sprintf("results_amp-per-%s_parcel-%s_gs-%s_fit-events-%s_lag-%s.csv",
    state, parcel, gs, fit, lag)
out.path <- file.path(bids.dir, sprintf("parcel_%s",
    parcel), sprintf("gs_%s", gs), sprintf("fit_events_%s",
    fit), "results")

if (!dir.exists(out.path)) {
    dir.create(out.path, recursive = TRUE)
}
# save data
write.csv(res, file.path(out.path, out.name))

###################################################################

# # write time to know when analysis begin
# current_time <- format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
# print(sprintf("[%s] Starting on %s state lag %s, fit=%s, gs=%s, parcel=%s per ROI",
#     current_time, state, lag, fit, gs, parcel))
# flush.console()

# # load all data
# pattern <- sprintf("sub-.*_run-.*_amp-per-%s_parcel-%s_gs-%s_fit-events-%s",
#     state, parcel, gs, fit)
# files <- list.files(path = bids.dir, pattern = pattern,
#     recursive = TRUE, full.names = TRUE)
# df <- lapply(files, read.csv) %>%
#     do.call(rbind, .)

# # clean data
# df$report <- ifelse(df$report == "NORECALL", "MINDBLANK",
#     df$report)
# df <- extend_events(df, how_many = 6, lag = lag, extend = 0)
# df <- df %>%
#     filter(state != "-1")
# df$time <- as.factor(df$time)
# df$state <- as.factor(df$state)
# df$subj_ID <- as.factor(df$subj_ID)

# # create a dataframe to store results from every roi
# resdf <- data.frame(contrast = character(), estimate = double(),
#     SE = double(), df = integer(), asymp.LCL = double(),
#     asymp.UCL = double(), z.ratio = double(), p.value = double(),
#     panov = double(), roi = double())

# # loop over all ROI, run GLM on ROI data and append GLM results in storage
# for (col in 0:(parcel - 1 + 19)) {

#     colname <- sprintf("X%s", col)
#     roi.df <- df %>%
#         select(all_of(c(colname, "state", "subj_ID"))) %>%
#         filter(.[[colname]] > 0)
#     formula <- as.formula(sprintf("%s ~ state + (1|subj_ID)",
#         colname))

#     roi.glmm <- glmer(formula, data = roi.df, family = Gamma(link = "inverse"))
#     roi.emm <- emmeans(roi.glmm, "state")
#     roi.pairs <- pairs(roi.emm, adjust = "none")

#     res <- summary(roi.pairs, infer = c(TRUE, TRUE))
#     res$panov <- Anova(roi.glmm)$`Pr(>Chisq)`
#     res$roi <- col

#     resdf <- rbind(resdf, res)
# }

# # adjust p values for contrasts and ROIs 
# resdf$p.adjust <- p.adjust(resdf$p.value, method = "fdr")

# # create out file
# out.name <- sprintf("results_amp-per-roi-x-%s_parcel-%s_gs-%s_fit-events-%s_lag-%s.csv",
#     state, parcel, gs, fit, lag)
# out.path <- file.path(bids.dir, sprintf("parcel_%s",
#     parcel), sprintf("gs_%s", gs), sprintf("fit_events_%s",
#     fit), "results")

# if (!dir.exists(out.path)) {
#     dir.create(out.path, recursive = TRUE)
# }

# # save results
# write.csv(resdf, file.path(out.path, out.name))