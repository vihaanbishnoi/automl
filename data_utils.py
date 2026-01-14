import pandas as pd


def load_and_clean_timeseries(
    file,
    time_col,
    index_cols,
    selected_cols
):
    df = pd.read_csv(file)

    df[time_col] = pd.to_datetime(df[time_col])

    # create composite index
    df = df.set_index(index_cols + [time_col]).sort_index()

    def interpolate_per_entity(group):
        # move entity to column -> index becomes DatetimeInde

        group = group.reset_index(level=index_cols)

        # time-based interpolation
        group = group.interpolate(method="time")

        # rebuild composite index
        group = group.set_index(index_cols, append=True)
        group = group.reorder_levels(index_cols + [time_col])

        return group

    df = (
        df[selected_cols]
        .groupby(level=index_cols)
        .apply(interpolate_per_entity)
        .dropna()
    )

    return df
