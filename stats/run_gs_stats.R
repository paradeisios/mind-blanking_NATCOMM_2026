#!/usr/bin/env Rscript

# Author: BOULAKIS Paradeisios Alexandros
# Date: 2025-03-12
# Email: paradeisios.boulakis@uliege.be
# Affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

###################################################################
library(lme4)
library(emmeans)
library(car)
library(tidyverse)
library(rcompanion)
library(rstatix)
library(easystats)
library(purrr)
library(argparse)

source('rutils/stats_helper.R')

###################################################################

# create a parser that will accept all the parameters of analysis
parser <- ArgumentParser()

parser$add_argument("--parcel", metavar = "parcel",
    type = "integer", nargs = "+", help = "Which parcellation to use")
parser$add_argument("--remove-gs", metavar = "gs", type = "character",
    nargs = "+", help = "Whether to use data where global signal are regressed")
parser$add_argument("--remove-task", metavar = "fit", type = "character",
    nargs = "+", help = "Whether to use data where experimental events are regressed")
parser$add_argument("--lag", metavar = "lag", type = "integer",
    nargs = "+", help = "Which lag to analyze")

args <- parser$parse_args()

parcel <- args$parcel
regress.gs <-  args$remove_gs
regress.task <-  args$remove_task
lag <- args$lag

###################################################################
if (regress.gs=='y') {regress.gs = 'True'} else {regress.gs = 'False'}
if (regress.task=='y') {regress.task = 'True'} else {regress.task = 'False'}

n.roi = parcel + 32
###################################################################
bids.dir <- '/data/project/mb_monash/bids/derivatives/'
gs.dir <- file.path(bids.dir,'analysis','global_signal')
gs.results.dir <- file.path(gs.dir,'results')

if (!dir.exists(gs.results.dir)) {
    dir.create(gs.results.dir, recursive = TRUE) 
}

###################################################################
gs.file.pattern = sprintf("*_desc-regressGS-%s_regressTask-%s_nROI-%s_lag-%s_global-signal-amplitude.tsv", regress.gs, regress.task, n.roi, lag)
gs.file.list <- list.files(path = gs.dir, pattern = gs.file.pattern, recursive = TRUE,full.names = TRUE) 
gs.df <- map_dfr(gs.file.list, read_tsv, show_col_types = FALSE)

gs.df |>
    filter(!(subj_id == "sub-207" & run_id == 4)) |> # bad run only 2 reports
    filter(!(subj_id == "sub-208" & run_id == 2)) |> # bad run only 2 reports
    mutate(
        subj_id = as.factor(subj_id),
        run_id = as.factor(run_id),
        mental = recode(mental, 'MINDWANDER' = 'OFFTASK', 'NORECALL' = 'MINDBLANK'),
        alert = recode(alert, 'ExSleepy' = 'Sleepy', 'ExAlert' = 'Alert'),
        mental = factor(mental, levels=c("ONTASK","OFFTASK","MINDBLANK")),
        alert = factor(alert, levels=c("Alert","Sleepy")),
    ) -> gs.df

# create file to save dataframe
df.fname <- sprintf("dataframe_all-subjects_regressGS-%s_regressTask-%s_nROI-%s_lag-%s_gs.tsv", regress.gs, regress.task, n.roi, lag)
write.table(gs.df, file.path(gs.results.dir, df.fname),sep = "\t",row.names = FALSE)

###################################################################
gs.df |>
  group_by(mental) |>
  summarise(summary = list(describe_distribution(global_signal_hilbert)), .groups = "drop") |>
  unnest_wider(summary) -> gs.mental.descriptive

df.fname <- sprintf("dataframe_all-subjects_regressGS-%s_regressTask-%s_nROI-%s_lag-%s_descriptive-mental-gs.tsv", regress.gs, regress.task, n.roi, lag)
write.table(gs.mental.descriptive, file.path(gs.results.dir, df.fname),sep = "\t",row.names = FALSE)

gs.df |>
  group_by(alert) |>
  summarise(summary = list(describe_distribution(global_signal_hilbert)), .groups = "drop") |>
  unnest_wider(summary) -> gs.alert.descriptive

df.fname <- sprintf("dataframe_all-subjects_regressGS-%s_regressTask-%s_nROI-%s_lag-%s_descriptive-alert-gs.tsv", regress.gs, regress.task, n.roi, lag)
write.table(gs.alert.descriptive, file.path(gs.results.dir, df.fname),sep = "\t",row.names = FALSE)
###################################################################

model.gs <- glmer(formula = global_signal_hilbert ~ mental * alert + (1| subj_id),
                         data = gs.df, 
                         family = Gamma(link = 'inverse'),
                         control = glmerControl(optimizer ='optimx', 
                                                optCtrl=list(method='nlminb')))

null.gs <-  glmer(formula = global_signal_hilbert ~  (1| subj_id),
                         data = gs.df, 
                         family = Gamma(link = 'inverse'))

emmeans(model.gs, pairwise ~ mental,adjust = 'none')$contrasts |> 
    as.data.frame() -> main_mental
emmeans(model.gs, pairwise ~ alert,adjust = 'none')$contrasts |> 
    as.data.frame() -> main_alert
emmeans(model.gs, pairwise ~ alert * mental) |> 
    pairs(simple = "mental", adjust = 'none')  |> 
    as.data.frame() |> 
    mutate(contrast = paste(alert, contrast, sep = " : ")) |> 
    select(contrast,estimate,SE,df,z.ratio, p.value) -> interactions

rbind(main_mental,main_alert,interactions) |> 
    mutate(p.value.adjusted = p.adjust(p.value, method='fdr')) -> res

res$model.chisq <- anova(null.gs,model.gs)$Chisq[2]
res$mode.pvalue <- anova(null.gs,model.gs)$`Pr(>Chisq)`[2]

# create file to save data
res.name <- sprintf("results_regressGS-%s_regressTask-%s_nROI-%s_lag-%s_gs.tsv", regress.gs, regress.task, n.roi, lag)
write.table(res, file.path(gs.results.dir, res.name),sep = "\t",row.names = FALSE)


