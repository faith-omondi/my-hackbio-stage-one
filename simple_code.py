import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from io import StringIO
from sklearn.datasets import load_breast_cancer

# Set visual style for plots
sns.set_theme(style="white", context="paper")

def translate_dna(dna_seq):
    """
    Translates a DNA sequence into a protein string.
    """
    print("Starting DNA translation...")
    
    # Standard genetic codon table
    codon_table = {
        'ATA':'I', 'ATC':'I', 'ATT':'I', 'ATG':'M',
        'ACA':'T', 'ACC':'T', 'ACG':'T', 'ACT':'T',
        'AAC':'N', 'AAT':'N', 'AAA':'K', 'AAG':'K',
        'AGC':'S', 'AGT':'S', 'TCA':'S', 'TCC':'S', 'TCG':'S', 'TCT':'S',
        'TTC':'F', 'TTT':'F', 'TTA':'L', 'TTG':'L', 'CTA':'L', 'CTC':'L', 'CTG':'L', 'CTT':'L',
        'TAC':'Y', 'TAT':'Y', 'TAA':'_', 'TAG':'_', 'TGA':'_',
        'TGC':'C', 'TGT':'C', 'TGG':'W',
        'CCA':'P', 'CCC':'P', 'CCG':'P', 'CCT':'P',
        'CAC':'H', 'CAT':'H', 'CAA':'Q', 'CAG':'Q',
        'CGA':'R', 'CGC':'R', 'CGG':'R', 'CGT':'R', 'AGA':'R', 'AGG':'R',
        'GTA':'V', 'GTC':'V', 'GTG':'V', 'GTT':'V',
        'GCA':'A', 'GCC':'A', 'GCG':'A', 'GCT':'A',
        'GAC':'D', 'GAT':'D', 'GAA':'E', 'GAG':'E',
        'GGA':'G', 'GGC':'G', 'GGG':'G', 'GGT':'G'
    }
    
    protein_seq = []
    dna_seq = dna_seq.upper()
    
    # Check for length warning but proceed
    if len(dna_seq) % 3 != 0:
        print("Warning: DNA sequence length not divisible by 3.")

    # Iterate through sequence in codon triplets
    for i in range(0, len(dna_seq), 3):
        codon = dna_seq[i:i+3]
        if len(codon) == 3:
            aa = codon_table.get(codon, 'X')
            if aa == '_': # Stop at stop codon
                break
            protein_seq.append(aa)
            
    return "".join(protein_seq)

def calculate_hamming_distance(slack_handle, twitter_handle):
    """
    Calculates Hamming distance, padding shorter string to match length.
    Returns the distance and the padded strings.
    """
    print(f"Calculating Hamming distance: '{slack_handle}' vs '{twitter_handle}'")
    
    # Find max length to determine necessary padding
    max_len = max(len(slack_handle), len(twitter_handle))
    
    # Pad strings to ensure equal length
    s1 = slack_handle.ljust(max_len, '_')
    s2 = twitter_handle.ljust(max_len, '_')
    
    distance = 0
    
    # Compare character by character
    for char1, char2 in zip(s1, s2):
        if char1 != char2:
            distance += 1
            
    return distance, s1, s2

def load_gene_expression_data():
    """
    Loads the gene expression counts dataset.
    """
    try:
        csv_data = """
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
        # Read from string directly into pandas
        df = pd.read_csv(StringIO(csv_data), index_col=0)
        print("Gene expression data loaded.")
        return df
    except Exception as e:
        print(f"Error loading gene expression data: {e}")
        return None

def load_differential_expression_data():
    """
    Loads differential expression data and adds significance categories.
    """
    try:
        csv_data = """
name,log2FoldChange,PAdj,-log10PAdj,significance
SYNGR1,-4.6,5.2e-217,216.28,down
SEPT3,-4.6,4.5e-204,203.34,down
RPL3,1.7,5.4e-134,133.26,ns
XBP1,2.8,7.3e-90,89.13,up
LGALS1,2.4,3.5e-56,55.45,up
SULT4A1,-6.4,7.5e-55,54.12,down
MCM5,3.3,2.7e-51,50.56,up
"""
        df = pd.read_csv(StringIO(csv_data))
        
        # Define categories based on fold change and p-value thresholds
        def categorize(row):
            if row['log2FoldChange'] > 1 and row['-log10PAdj'] > 1.3:
                return 'Upregulated'
            elif row['log2FoldChange'] < -1 and row['-log10PAdj'] > 1.3:
                return 'Downregulated'
            else:
                return 'Not Significant'

        df['category'] = df.apply(categorize, axis=1)
        print("Differential expression data loaded.")
        return df
    except Exception as e:
        print(f"Error loading differential expression data: {e}")
        return None

def load_clinical_data():
    """
    Loads the Breast Cancer dataset from sklearn.
    """
    try:
        data = load_breast_cancer()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['diagnosis'] = data.target
        # Map numerical target to readable labels
        df['diagnosis'] = df['diagnosis'].map({0: 'Malignant', 1: 'Benign'})
        print(f"Clinical data loaded ({len(df)} samples).")
        return df
    except Exception as e:
        print(f"Error loading clinical data: {e}")
        return None

def generate_plots(df_gene, df_diff, df_clin):
    """
    Generates all requested visualization plots in a grid layout.
    """
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 3)
    
    # 1. Heatmap of Gene Expression
    ax1 = fig.add_subplot(gs[0, 0])
    sns.heatmap(
        df_gene, 
        cmap="Blues", 
        linewidths=0.5, 
        linecolor='gray',
        cbar_kws={'label': 'Normalized Counts'},
        ax=ax1
    )
    ax1.set_title('A: Gene Expression Heatmap')

    # 2. Volcano Plot
    ax2 = fig.add_subplot(gs[0, 1])
    sns.scatterplot(
        data=df_diff, 
        x='log2FoldChange', 
        y='-log10PAdj',
        hue='significance',
        hue_order=['up', 'down', 'ns'],
        palette={'up': '#2ca02c', 'down': '#ff7f0e', 'ns': '#7f7f7f'},
        ax=ax2
    )
    # Mark significance thresholds
    ax2.axvline(x=1, color='gray', linestyle='--', linewidth=1)
    ax2.axvline(x=-1, color='gray', linestyle='--', linewidth=1)
    ax2.axhline(y=50, color='gray', linestyle='--', linewidth=1) 
    ax2.set_title('B: Volcano Plot')
    ax2.grid(True, alpha=0.3)
    ax2.legend(title='Significance')

    # 3. Scatter Plot (Radius vs Texture)
    ax3 = fig.add_subplot(gs[0, 2])
    sns.scatterplot(
        data=df_clin, 
        x='mean radius', 
        y='mean texture',
        hue='diagnosis', 
        style='diagnosis',
        palette={'Malignant': '#1f77b4', 'Benign': '#ff7f0e'},
        ax=ax3
    )
    ax3.set_title('C: Radius vs Texture')
    ax3.grid(True, linestyle=':')

    # 4. Correlation Matrix Heatmap
    ax4 = fig.add_subplot(gs[1, 0])
    cols = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness', 'mean compactness']
    corr_mat = df_clin[cols].corr()
    sns.heatmap(
        corr_mat, 
        annot=True, 
        fmt=".2f", 
        cmap="coolwarm", 
        linewidths=0.5,
        ax=ax4
    )
    ax4.set_title('D: Feature Correlation')

    # 5. Scatter Plot (Smoothness vs Compactness)
    ax5 = fig.add_subplot(gs[1, 1])
    sns.scatterplot(
        data=df_clin, 
        x='mean smoothness', 
        y='mean compactness',
        hue='diagnosis',
        alpha=0.7,
        ax=ax5
    )
    ax5.set_title('E: Smoothness vs Compactness')
    ax5.legend(loc='upper left')

    # 6. Density Plot (Tumor Area)
    ax6 = fig.add_subplot(gs[1, 2])
    sns.kdeplot(
        data=df_clin, 
        x='mean area', 
        hue='diagnosis',
        fill=True, 
        common_norm=False,
        palette="muted",
        ax=ax6
    )
    ax6.set_title('F: Tumor Area Density')

    plt.tight_layout()
    plt.show()
    print("Plots generated successfully.")

def main():
    print("Starting Analysis...")
    
    # Part 1: Bioinformatics Utilities
    insulin_dna = "ATGGCCCTGTGGATGCGCCTCCTGCCCCTGCTGGCGCTGCTGGCCCTCTGGGGACCTGACCCAGCCGCAGCCTTTGTGAACCAACACCTGTGCGGCTCACACCTGGTGGAAGCTCTCTACCTAGTGTGCGGGGAACGAGGCTTCTTCTACACACCCAAGACCCGCCGGGAGGCAGAGGACCTGCAGGTGGGGCAGGTGGAGCTGGGCGGGGGCCCTGGTGCAGGCAGCCTGCAGCCCTTGCCCGAGCTCTACCTGCTGTGCAACTCCTACGGGTGGGCCTACGTGGACAGCCAGGCTGGCCTCGACTCC"
    protein = translate_dna(insulin_dna)
    print(f"Protein Translation: {protein[:15]}... (Length: {len(protein)})")
    
    slack = "faith"
    twitter = "apobangpo"
    dist, slack_padded, twitter_padded = calculate_hamming_distance(slack, twitter)
    print(f"Hamming Distance: {dist}")
    print(f"Padded Comparison: '{slack_padded}' vs '{twitter_padded}'\n")

    # Part 2: Data Visualization
    df_gene = load_gene_expression_data()
    df_diff = load_differential_expression_data()
    df_clin = load_clinical_data()
    
    if df_gene is not None and df_diff is not None and df_clin is not None:
        generate_plots(df_gene, df_diff, df_clin)
    else:
        print("Error: Dataset loading failed.")

if __name__ == "__main__":
    main()
