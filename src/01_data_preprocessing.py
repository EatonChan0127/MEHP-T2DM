import os
import pandas as pd
import numpy as np
import GEOparse

def process_geo_dataset(geo_id, target_genes, split_type):
    print(f"Processing {geo_id}...")
    # This will download the SOFT file if it doesn't exist yet
    gse = GEOparse.get_GEO(geo=geo_id, destdir="data/raw/", how='full')
    
    # Extract clinical/phenotype data
    phenotypes = gse.phenotype_data
    
    label_map = {}
    if split_type == 'train':
        # GSE18732 -> Title contains 'normal' or 'diabetic' (and 'glucoseIntolerant' to filter)
        for idx, row in phenotypes.iterrows():
            title = str(row.get('title', '')).lower()
            if 'glucose intolerant' in title or 'glucoseintolerant' in title:
                continue
            if 'normal' in title:
                label_map[idx] = 0
            elif 'diabetic' in title:
                label_map[idx] = 1
    elif split_type == 'valid':
        # GSE29221 -> characteristics_ch1 contains 'disease state: non-diabetic' or 'disease state: diabetic'
        # Important: check 'non-diabetic' before 'diabetic'
        for idx, row in phenotypes.iterrows():
            title = str(row.get('title', '')).lower()
            if 'non-diabetic' in title:
                label_map[idx] = 0
            elif 'diabetic' in title:
                label_map[idx] = 1

    if not label_map:
        raise ValueError(f"No labels could be mapped for {geo_id}.")

    # Keep only samples we mapped
    samples_to_keep = list(label_map.keys())
    
    # Extract expression data
    # Usually expression data is in a DataFrame: gse.pivot_samples('VALUE')
    expr = gse.pivot_samples('VALUE')
    
    # Keep only mapped samples
    expr = expr.loc[:, expr.columns.isin(samples_to_keep)]
    
    # Get platform mapping (Probe to Gene Symbol)
    gpl_name = list(gse.gpls.keys())[0]
    gpl = gse.gpls[gpl_name]
    probe_mapping = gpl.table
    
    # Common column names for Gene Symbol
    symbol_col = None
    possible_cols = ['Gene Symbol', 'Gene_Symbol', 'GeneSymbol', 'Symbol', 'GENE_SYMBOL', 'gene_assignment', 'ILMN_Gene', 'gene_id', 'Gene', 'gene']
    for col in possible_cols:
        if col in probe_mapping.columns:
            symbol_col = col
            break
            
    if symbol_col is None:
        print(f"Available columns in {gpl_name}: {list(probe_mapping.columns.values)}")
        print(f"Could not find a standard Gene Symbol column in {gpl_name}. Attempting fallback...")
        
        # Check if ID contains Ensembl Transcript IDs (e.g. ENST...)
        sample_ids = probe_mapping['ID'].dropna().astype(str).tolist()
        if any('ENST' in i for i in sample_ids[:100]):
            print("Detected Ensembl Transcript IDs. Falling back to mygene mapping...")
            try:
                import mygene
                mg = mygene.MyGeneInfo()
                
                # Strip suffixes like '_at'
                query_ids = [i.split('_')[0] for i in sample_ids]
                unique_queries = list(set(query_ids))
                print(f"Querying {len(unique_queries)} unique ENST IDs...")
                
                res = mg.querymany(unique_queries, scopes='ensembl.transcript', fields='symbol', species='human', as_dataframe=True)
                
                if 'symbol' in res.columns:
                    # Reset index just in case and map query to symbol
                    # The index of 'res' is the query term (the ENST ID)
                    enst_to_symbol = res['symbol'].dropna().to_dict()
                    probe_mapping['Gene Symbol'] = probe_mapping['ID'].apply(
                        lambda x: enst_to_symbol.get(str(x).split('_')[0], np.nan)
                    )
                    symbol_col = 'Gene Symbol'
                else:
                    raise ValueError(f"mygene returned no 'symbol' column for {gpl_name}")
            except ImportError:
                print("mygene package not found. Using 'ID' column as fallback.")
                probe_mapping['Gene Symbol'] = probe_mapping['ID']
                symbol_col = 'Gene Symbol'
        else:
            print("Fallback: Using ID column as the symbol column.")
            probe_mapping['Gene Symbol'] = probe_mapping['ID']
            symbol_col = 'Gene Symbol'
        
    if symbol_col == 'gene_assignment':
        # Affymetrix arrays sometimes have 'gene_assignment' like 'ENST000... // TRN // ...'
        probe_mapping['Gene Symbol'] = probe_mapping[symbol_col].apply(
            lambda x: str(x).split('//')[1].strip() if '//' in str(x) else np.nan
        )
        symbol_col = 'Gene Symbol'
        
    # Create probe to gene mapping dict mapping
    probe_to_gene = dict(zip(probe_mapping['ID'], probe_mapping[symbol_col]))
    
    # Map indices of expr to gene symbols
    expr.index = expr.index.map(probe_to_gene)
    expr = expr[expr.index.notna()] # drop unmapped
    expr = expr[expr.index != 'nan']
    expr = expr[expr.index != '']
    
    # Split multiple genes joined by '///' if applicable
    expr.index = [str(idx).split('///')[0].strip() for idx in expr.index]
    
    # Take the mean of probes mapping to the same gene
    expr = expr.groupby(expr.index).mean()
    
    # Filter by target genes
    available_targets = [g for g in target_genes if g in expr.index]
    print(f"{geo_id} - Found {len(available_targets)} / {len(target_genes)} target genes.")
    expr = expr.loc[available_targets].T
    
    # Standardize expression per gene (z-score)
    expr = (expr - expr.mean()) / expr.std()
    
    # Add target genes that were missing, fill with 0 (mean after standardization)
    for g in target_genes:
        if g not in expr.columns:
            expr[g] = 0.0
            
    # Ensure columns have same order as 24.csv
    expr = expr[target_genes]
    
    # Add label
    expr['label'] = expr.index.map(label_map)
    
    # Sanity checks
    labels = expr['label'].value_counts()
    print(f"{geo_id} Label Distribution:\n{labels}")
    
    if len(labels) != 2:
        raise ValueError(f"Expected exactly 2 classes for {split_type}, found {len(labels)}")
    
    if split_type == 'train':
        assert len(expr) == 92, f"Expected 92 samples for train, got {len(expr)}"
        assert labels[0] == 47 and labels[1] == 45, "Distribution mismatch for GSE18732"
    elif split_type == 'valid':
        assert len(expr) == 24, f"Expected 24 samples for valid, got {len(expr)}"
        assert labels[0] == 12 and labels[1] == 12, "Distribution mismatch for GSE29221"
        
    return expr

def main():
    print("Loading target genes from PPI_Top20.csv...")
    target_genes_df = pd.read_csv('data/raw/PPI_Top20.csv', skiprows=1)
    target_genes = target_genes_df['Name'].dropna().unique().tolist()
    print(f"Total target genes: {len(target_genes)}")
    
    print("Processing Train Dataset (GSE18732)...")
    train_df = process_geo_dataset('GSE18732', target_genes, 'train')
    train_df.to_csv('data/processed/data_train.csv', index=False)
    print("Saved data_train.csv")
    
    print("Processing Validation Dataset (GSE29221)...")
    valid_df = process_geo_dataset('GSE29221', target_genes, 'valid')
    valid_df.to_csv('data/processed/data_valid.csv', index=False)
    print("Saved data_valid.csv")
    
    print("Done!")

if __name__ == "__main__":
    main()
