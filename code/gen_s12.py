import pandas as pd
df = pd.read_csv(r'C:\Users\Jie\Desktop\lll\lun\lunwen\paper1\latex_sivp\scripts\results_recompute\crossfit_aligned_raw.csv')
g = df.groupby('algo').mean(numeric_only=True).round(4)
share = ((g.f1_b5-g.f1_b0)/(g.f1_xfit-g.f1_b0)*100).round(1)
name = {'zscore':'Z-score','iforest':'Isolation Forest','ecod':'ECOD','ae':'Autoencoder','mcd':'Robust covariance','pca':'PCA','hbos':'HBOS','ocsvm':'One-Class SVM','lof':'LOF','knn':'kNN'}
for a in ['zscore','iforest','ecod','ae','mcd','pca','hbos','ocsvm','lof','knn']:
    print(f"{name[a]} & {g.loc[a,'f1_b0']:.4f} & {g.loc[a,'f1_b5']:.4f} & --- & --- & {share[a]:.1f} \\\\")
