from app.data.window_builder import create_processed_dataset


if __name__ == "__main__":
    df = create_processed_dataset()
    print(f"processed_windows={len(df)} records={df.record_id.nunique()}")

