import csv

path = r"C:\Projekte\saru\data\zurich_mav\ground_truth\GroundTruthAGL.csv"
with open(path, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    print(reader.fieldnames)
    for i in range(3):
        row = next(reader)
        print(row)
