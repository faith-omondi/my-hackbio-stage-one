# my-hackbio-stage-one
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from io import StringIO
from sklearn.datasets import load_breast_cancer

# sns.set_style("white")
# sns.set_context("paper")

# Data 1
gene_exp_csv = """
,HBR_1,HBR_2,HBR_3,UHR_1,UHR_2,UHR_3
SULT4A1,375,343.6,339.4,3.5,6.9,2.6
MPPED1,157.8,158.4,162.6,0.7,3,2.6
PRAME,0,0,0,568.9,467.3,519.2
IGLC2,0,0,0,488.6,498,457.5
IGLC3,0,0,0,809.7,313.8,688
CDC45,2.6,1,0,155,152.5,149.9
CLDN5,77.6,88.5,67.2,1.4,2,0
PCAT14,0,0,1.2,139.8,154.4,155.1
RP5-1119A7.17,53,57.6,51.9,0,0,0
MYO18B,0,0,0,59.5,84.2,56.5
RP3-323A16.1,0,0,1.2,51.9,76.2,53.1
CACNG2,42.7,35,56.6,0,1,0
"""
df1 = pd.read_csv(StringIO(gene_exp_csv), index_col=0)
print(df1.head()) # checking data

# Data 2
diff_exp_csv = """
name,log2FoldChange,PAdj,-log10PAdj,significance
SYNGR1,-4.6,5.2e-217,216.2839966563652,down
SEPT3,-4.6,4.5e-204,203.34678748622466,down
YWHAH,-2.5,4.7e-191,190.3279021420643,down
RPL3,1.7,5.4e-134,133.26760624017703,ns
PI4KA,-2.0,2.9e-118,117.53760200210104,down
SEZ6L,-5.1,4.2e-109,108.3767507096021,down
MIAT,-4.1,1.2e-106,105.92081875395237,down
MAPK8IP2,-5.7,8.5e-104,103.07058107428571,down
SEPT5,-2.7,9.9e-103,102.00436480540245,down
MYH9,1.7,9.1e-100,99.0409586076789,ns
SHANK3,-4.0,5.7e-99,98.24412514432751,down
CBX6,-1.9,3.4e-92,91.46852108295775,ns
XBP1,2.8,7.3e-90,89.13667713987954,up
NPTXR,-3.3,2e-87,86.69897000433602,down
TEF,-3.8,4.9e-85,84.30980391997149,down
MLC1,-5.1,1e-73,73.0,down
MGAT3,-4.0,3.7e-70,69.431798275933,down
LGALS1,2.4,3.5e-56,55.455931955649724,up
NEFH,-3.8,6.7e-56,55.17392519729918,down
SULT4A1,-6.4,7.5e-55,54.1249387366083,down
GNAZ,-3.7,1.5e-53,52.82390874094432,down
CBX7,-3.7,2.5e-51,50.60205999132796,down
MCM5,3.3,2.7e-51,50.56863623584101,up
DGCR5,-5.1,2e-50,49.69897000433602,down
RANBP1,2.4,5.1e-50,49.29242982390206,up
EIF3D,1.9,9.6e-45,44.01772876696043,ns
SBF1,-1.3,2.7e-43,42.56863623584101,ns
ATF4,1.3,1.7e-39,38.769551078621724,ns
SGSM1,-5.1,2.3e-39,38.63827216398241,down
XRCC6,1.1,9.1e-39,38.04095860767891,ns
FAM19A5,-3.7,4.3e-36,35.36653154442041,down
RBFOX2,-1.2,2.1e-35,34.67778070526608,ns
MICAL3,-1.6,1.9e-32,31.72124639904717,ns
DUXAP8,4.4,3.8e-31,30.42021640338319,up
ATP6V1E1,-1.5,5.3e-31,30.27572413039921,ns
TNRC6B,-1.1,1e-26,25.0,ns
CACNA1I,-5.9,2.7e-25,24.568636235841012,down
MPPED1,-6.4,1.2e-24,23.920818753952375,down
ELFN2,-3.1,7.3e-24,23.136677139879545,down
CELSR1,5.4,3.5e-23,22.455931955649724,up
RFPL1S,-5.9,2.9e-22,21.537602002101043,down
SLC25A18,-4.2,4.9e-22,21.309803919971486,down
MAPK1,-0.9,6.2e-22,21.207608310501747,ns
PVALB,-3.0,7.8e-22,21.10790539730952,down
LARGE,-1.9,1.8e-20,19.744727494896694,ns
SYN3,-3.5,7.1e-19,18.148741651280925,down
AIFM3,-3.6,9.1e-19,18.040958607678906,down
PIK3IP1,-2.3,1.5e-18,17.82390874094432,down
PRAME,11.2,2.1e-18,17.67778070526608,up
ACO2,-1.2,4e-18,17.397940008672037,ns
IGLC2,11.1,4.8e-18,17.318758762624412,up
CSDC2,-4.7,8.2e-18,17.086186147616285,down
GUCD1,1.8,1.4e-17,16.853871964321762,ns
RTN4R,-3.1,7.7e-17,16.113509274827518,down
KIAA0930,-1.2,8.1e-17,16.09151498112135,ns
SERPIND1,3.1,3.9e-16,15.4089353929735,up
ADSL,1.9,8e-16,15.096910013008056,ns
EIF3L,1.0,2.1e-15,14.67778070526608,ns
PANX2,-3.6,2.7e-15,14.568636235841012,down
IGLC3,11.5,2.7e-15,14.568636235841012,up
PISD,-1.4,2.9e-15,14.537602002101044,ns
LIF,5.0,3.3e-15,14.481486060122112,up
PRODH,-2.1,1.7e-14,13.769551078621726,down
APOL6,1.7,4.9e-14,13.309803919971486,ns
GTSE1,5.7,1.1e-13,12.958607314841775,up
ADRBK2,-1.3,1.2e-13,12.920818753952375,ns
CDC45,7.0,2.3e-13,12.638272163982407,up
ZC3H7B,-0.8,2.9e-13,12.537602002101044,ns
DGCR6,-2.6,2.9e-13,12.537602002101044,down
TIMP3,0.9,4.1e-13,12.387216143280265,ns
ARVCF,-1.8,5.9e-13,12.229147988357855,ns
SELM,-2.5,9.4e-13,12.0268721464003,down
KDELR3,3.4,1.9e-12,11.721246399047171,up
CHEK2,4.5,2e-12,11.698970004336019,up
INPP5J,-3.2,2.3e-12,11.638272163982407,down
SUN2,-1.1,2.3e-12,11.638272163982407,ns
TSPO,2.8,4e-12,11.397940008672037,up
KCNJ4,-5.3,4.7e-12,11.327902142064282,down
CLDN5,-6.1,4.9e-12,11.309803919971486,down
RAC2,3.3,8.7e-12,11.060480747381382,up
SLC25A1,1.8,3.6e-11,10.443697499232712,ns
RP5-1039K5.19,-1.4,4.8e-11,10.318758762624412,ns
CARD10,3.9,5.5e-11,10.259637310505756,up
"""
df2 = pd.read_csv(StringIO(diff_exp_csv))

# Data 3
data_bc = load_breast_cancer()
df3 = pd.DataFrame(data_bc.data, columns=data_bc.feature_names)
df3['diagnosis'] = data_bc.target
df3['diagnosis'] = df3['diagnosis'].map({0: 'M', 1: 'B'})

# Plotting

# Heatmap
plt.figure(figsize=(8, 6))
# clustermap
sns.clustermap(df1, cmap="Blues", standard_scale=0, figsize=(6, 6))
plt.show()

# Volcano
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df2, x='log2FoldChange', y='-log10PAdj',
    hue='significance',
    hue_order=['up', 'down', 'ns'],
    palette={'up': 'green', 'down': 'orange', 'ns': 'grey'}
)
plt.axvline(x=1, color='grey', linestyle='--')
plt.axvline(x=-1, color='grey', linestyle='--')
plt.title('B: Volcano Plot of Differential Expression')
plt.show()

# Texture vs Radius
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df3, x='mean radius', y='mean texture',
    hue='diagnosis', style='diagnosis',
    palette={'M': '#1f77b4', 'B': '#ff7f0e'}
)
plt.xlabel('Radius Mean')
plt.ylabel('Texture Mean')
plt.title('C: Scatter Plot')
plt.show()

# Correlation
plt.figure(figsize=(8, 6))
cols = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness', 'mean compactness']
corr_matrix = df3[cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='Blues', fmt=".1f")
plt.title('D: Correlation Heatmap')
plt.show()

# Smoothness vs Compactness
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df3, x='mean smoothness', y='mean compactness',
    hue='diagnosis',
    palette={'M': '#1f77b4', 'B': '#ff7f0e'}
)
plt.xlabel('Smoothness Mean')
plt.ylabel('Compactness Mean')
plt.title('E: Scatter Plot')
plt.show()

# Density
plt.figure(figsize=(8, 6))
sns.kdeplot(
    data=df3, x='mean area', hue='diagnosis',
    fill=True,
    palette={'M': '#1f77b4', 'B': '#ff7f0e'}
)
plt.xlabel('Area Mean')
plt.title('F: Density Plot')
plt.show()
