#!/usr/bin/env Rscript
###################################################################
suppressMessages(library(tidyverse))
suppressMessages(library(argparse))
suppressMessages(library(emmeans))
suppressMessages(library(car))
suppressMessages(library(lme4))

source('../stats/rutils/stats_helper.R')
###################################################################

bids.dir <- '/data/project/mb_monash/bids/rest/derivatives/analysis/with_subcortical/'
distance.dir <- file.path(bids.dir,'distances')

###################################################################

# create a parser that will accept all the parameters of analysis
parser <- ArgumentParser()

parser$add_argument("--parcel", metavar = "parcel", type = "integer", nargs = "+",
    help = "Which parcellation to use")
parser$add_argument("--gs", metavar = "gs", type = "character", nargs = "+",
    help = "Whether to use data where global signal are regressed")
parser$add_argument("--fit", metavar = "fit", type = "character", nargs = "+",
    help = "Whether to use data where experimental events are regressed")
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
lag <- args$lag
metric <- args$metric
cluster <- args$cluster

###################################################################

# time of onset to monitor when analysis begins
current_time <- format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
print(sprintf("[%s] Starting metric=%s, cluster=%s lag=%s, fit=%s, gs=%s, parcel=%s across all ROI",
    current_time,  metric, cluster, lag, fit, gs, parcel))
flush.console()

###################################################################

# grab all distance files
pattern <- sprintf("distances_metric-%s_cluster-%s_parcel-%s_gs-%s_fit-events-%s",
    metric, cluster, parcel, gs, fit)
files <- list.files(path = distance.dir, pattern = pattern, recursive = TRUE,
    full.names = TRUE)
    
# merge all distance files
df <- read.csv(files, sep = "\t") %>%
  mutate(
    alert = sapply(strsplit(alert, "_"), `[`, 1),
    mental = sapply(strsplit(mental, "_"), `[`, 1),
    mental = ifelse(mental == "NORECALL", "MINDBLANK", mental)
  )

# create vector of mental state preprobe reports
mental.df <- df %>%
  mutate(report=mental) 
mental.df <- extend_events(mental.df, how_many = 5, lag = lag, extend = 1)

# create vector of alert level preprobe reports
alert.df <- df %>%
  mutate(report=alert) 
alert.df <- extend_events(alert.df, how_many = 5, lag = lag, extend = 1)

# merge into one pretty dataframe
distance.df <- mental.df %>%
  mutate(mental.state = state,
        alert.state = alert.df$state
        )%>%
  filter(!(subj_ID == 'sub-208' & run_ID == 2)) %>%
  mutate(run_ID = if_else(subj_ID == 'sub-207' & run_ID == 22, 4, run_ID),
          subj_ID = as.factor(subj_ID),
          run_ID = as.factor(run_ID)) %>%  
  filter(mental.state != '-1' & alert.state != '-1')


  ###############################################################
res.list <- list()

for (c in seq(cluster)){ 

    formula <- sprintf('P%s ~ mental.state * alert.state', c) #create the formula
    glmm <- glm(formula = formula,data = distance.df, family=Gamma(link='inverse')) # fit model
    emm <- emmeans(glmm, ~mental.state * alert.state, type = "response") 
    custom <- list(
                    'MINDBLANK - MINDWANDER' = rep(c(1,-1,0),4),
                    'MINDBLANK - ONTASK' = rep(c(1,0,-1),4),
                    'MINDWANDER - ONTASK' = rep(c(0,1,-1),4),

                    'ExAlert - Alert' = c(rep(-1,3),rep(1,3),rep(0,6)),
                    'ExAlert - Sleepy' = c(rep(0,3),rep(1,3),rep(0,3),rep(-1,3)),
                    'ExAlert - ExSleepy' = c(rep(0,3),rep(1,3),rep(-1,3),rep(0,3)),
                    'Alert - Sleepy' = c(rep(1,3),rep(0,3),rep(0,3),rep(-1,3)),
                    'Alert - ExSleepy' = c(rep(1,3),rep(0,3),rep(-1,3),rep(0,3)),
                    'Sleepy - ExSleepy' = c(rep(0,3),rep(0,3),rep(-1,3),rep(1,3)),

                    'Alert : MINDBLANK-MINDWANDER' = c(1,-1, 0, rep(0,9)),
                    'Alert : MINDBLANK-ONTASK' = c(1,0,-1,rep(0,9)),
                    'Alert : MINDWANDER-ONTASK' = c(0,1,-1,rep(0,9)),

                    'ExAlert : MINDBLANK-MINDWANDER' = c(rep(0,3),1,-1,0,rep(0,6)),
                    'ExAlert : MINDBLANK-ONTASK' = c(rep(0,3),1,0,-1,rep(0,6)),
                    'ExAlert : MINDWANDER-ONTASK' = c(rep(0,3),0,1,-1,rep(0,6)),

                    'ExSleepy : MINDBLANK-MINDWANDER' = c(rep(0,6),1,-1,0,rep(0,3)),
                    'ExSleepy : MINDBLANK-ONTASK' = c(rep(0,6),1,0,-1,rep(0,3)),
                    'ExSleepy : MINDWANDER-ONTASK' = c(rep(0,6),0,1,-1,rep(0,3)),         

                    'Sleepy : MINDBLANK-MINDWANDER' = c(rep(0,9),1,-1,0),
                    'Sleepy : MINDBLANK-ONTASK' = c(rep(0,9),1,0,-1),
                    'Sleepy : MINDWANDER-ONTASK' = c(rep(0,9),0,1,-1)
                )  
    emm.cont <- contrast(emm, custom, adjust = "fdr") # get fdr corrected contrasts
    res <- summary(emm.cont, infer = c(TRUE, TRUE)) # format contrasts into dataframe with confint and pvals
    res$panov <- Anova(glmm)$`Pr(>Chisq)` *  cluster # get model pval
    res$pattern <- c
    res$cluster <- cluster

    res.list[[c]] <- res
}
res.df <- do.call(rbind, res.list)


# create file to save data
out.distance.name <- sprintf("dataframe_coupling_metric-%s_cluster-%s_parcel-%s_gs-%s_fit-events-%s_lag-%s.csv",
    metric, cluster, parcel, gs, fit, lag)
out.results.name <- sprintf("results_coupling_metric-%s_cluster-%s_parcel-%s_gs-%s_fit-events-%s_lag-%s.csv",
    metric, cluster, parcel, gs, fit, lag)
    
out.path <- file.path(distance.dir, sprintf("parcel_%s",parcel), sprintf("gs_%s", gs), sprintf("fit_events_%s",fit), "results")

if (!dir.exists(out.path)) {
    dir.create(out.path, recursive = TRUE)
}
# save data
write.csv(res.df, file.path(out.path, out.results.name))
write.csv(distance.df, file.path(out.path, out.distance.name))

