import csv
import glob
import os

in_dir = '/Users/trghoangminh/Desktop/DDM/sentiment-analysis/data/sentiment labelled sentences'
out_file = '/Users/trghoangminh/Desktop/DDM/sentiment-analysis/data/dataset.csv'

txt_files = glob.glob(os.path.join(in_dir, '*_labelled.txt'))

with open(out_file, 'w', encoding='utf-8', newline='') as f_out:
    writer = csv.writer(f_out)
    writer.writerow(['text', 'label'])
    for txt in txt_files:
        with open(txt, 'r', encoding='utf-8') as f_in:
            for line in f_in:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    writer.writerow(parts)
    print("CSV created successfully!")
