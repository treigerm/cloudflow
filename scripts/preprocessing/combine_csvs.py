import argparse
import json
from pathlib import Path

import pandas as pd


def main(input_dir, year, start_month, end_month, output_csv, max_num_tiles=None):
    input_path = Path(input_dir)
    csvs = []
    jsons = []

    for month in range(start_month, end_month + 1):
        pattern = f"*{year}_{month:02d}_*.csv"
        matching_files = list(input_path.glob(pattern))
        csvs.extend(matching_files)

        # Find corresponding JSON files
        json_pattern = f"*{year}_{month:02d}_*.json"
        matching_jsons = list(input_path.glob(json_pattern))
        jsons.extend(matching_jsons)

    if len(csvs) == 0:
        print(f"No CSV files found for months {start_month} to {end_month}")
        return

    print(f"Found {len(csvs)} CSV files to combine")
    df_list = []
    for input_csv in csvs:
        try:
            df = pd.read_csv(input_csv)
        except pd.errors.EmptyDataError:
            # Days without any granules (e.g. the April 2022 Aqua outage)
            # produce empty CSVs.
            print(f"Skipping empty CSV: {input_csv}")
            continue
        df_list.append(df)
    combined_df = pd.concat(df_list, ignore_index=True)
    if max_num_tiles is not None and len(combined_df) > max_num_tiles:
        combined_df = combined_df.sample(n=max_num_tiles, random_state=42)

    combined_df.to_csv(output_csv, index=False)

    # Process JSON files
    if len(jsons) > 0:
        print(f"Found {len(jsons)} JSON files to combine")

        combined_json = None
        global_min = None
        global_max = None

        for json_file in jsons:
            with open(json_file) as f:
                data = json.load(f)

            if combined_json is None:
                # Initialize with first file
                combined_json = {
                    "bands": data["bands"],
                    "band_wavelengths": data["band_wavelengths"],
                }
                global_min = data["min"][:]
                global_max = data["max"][:]
            else:
                # Verify bands and wavelengths match
                if data["bands"] != combined_json["bands"]:
                    print(f"Warning: bands mismatch in {json_file}")
                if data["band_wavelengths"] != combined_json["band_wavelengths"]:
                    print(f"Warning: band_wavelengths mismatch in {json_file}")

                # Update global min/max
                for i in range(len(global_min)):
                    global_min[i] = min(global_min[i], data["min"][i])
                    global_max[i] = max(global_max[i], data["max"][i])

        combined_json["min"] = global_min
        combined_json["max"] = global_max

        # Save combined JSON
        output_json = output_csv.replace(".csv", ".json")
        with open(output_json, "w") as f:
            json.dump(combined_json, f, indent=4)
        print(f"Combined JSON saved to {output_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Directory containing the CSV files to combine.",
    )
    parser.add_argument(
        "--year",
        type=int,
        required=True,
        help="Year of the data to combine.",
    )
    parser.add_argument(
        "--start-month",
        type=int,
        required=True,
        help="Starting month (inclusive).",
    )
    parser.add_argument(
        "--end-month",
        type=int,
        required=True,
        help="Ending month (inclusive).",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        required=True,
        help="Path to the output combined CSV file.",
    )
    parser.add_argument(
        "--max-num-tiles",
        type=int,
        default=None,
        help="Maximum number of tiles to include in the combined CSV.",
    )
    args = parser.parse_args()
    main(
        args.input_dir,
        args.year,
        args.start_month,
        args.end_month,
        args.output_csv,
        max_num_tiles=args.max_num_tiles,
    )
