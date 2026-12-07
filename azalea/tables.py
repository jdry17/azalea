import sqlalchemy as sa

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s"
}

metadata = sa.MetaData(naming_convention=NAMING_CONVENTION)

DATASETS_TABLE_NAME = "datasets"
DATASET_SPANS_TABLE_NAME = "dataset_spans"
DATASET_KEYS_TABLE_NAME = "dataset_keys"
DATASET_KEY_LABELS_TABLE_NAME = "dataset_key_labels"

datasets_table = sa.Table(
    DATASETS_TABLE_NAME,
    metadata,
    sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
    sa.Column("name", sa.String(), unique=True, nullable=False),
    sa.Column("creation_time", sa.DateTime(), nullable=False)
)

# only time-series loaders write to dataset spans table
dataset_spans_table = sa.Table(
    DATASET_SPANS_TABLE_NAME,
    metadata,
    sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
    sa.Column("creation_time", sa.DateTime(), nullable=False),
    sa.Column("dataset_id", sa.ForeignKey(datasets_table.c.id, ondelete="CASCADE"),
              nullable=False),
    sa.Column("key", sa.String(), nullable=False),
    sa.Column("start_time", sa.DateTime(), nullable=False),
    sa.Column("end_time", sa.DateTime(), nullable=False),
    # nullable for backwards compatibility
    sa.Column("row_count", sa.Integer(), nullable=True),
    sa.Column("data_start_time", sa.DateTime(), nullable=True),
    sa.Column("data_end_time", sa.DateTime(), nullable=True),
    sa.PrimaryKeyConstraint("id", "creation_time"),
    # index below will speed up get_dataset_spans function in datasets code
    sa.Index(
        "dataset_spans_dataset_id_key_start_time_end_time_idx",
        "dataset_id",
        "key",
        "start_time",
        "end_time",
        # include row count and creation time for index-only scan
        postgresql_include=["row_count", "creation_time"]
    ),
    # index below speeds up dataset span stats queries
    # include dataset_id too as it may allow index-only scan
    sa.Index(
        "dataset_spans_creation_time_dataset_id_idx",
        "creation_time",
        "dataset_id",
        # include row count and creation time for index-only scan
        postgresql_include=["row_count", "key"]
    )
)

dataset_keys_table = sa.Table(
    DATASET_KEYS_TABLE_NAME,
    metadata,
    sa.Column("dataset_id", sa.ForeignKey(datasets_table.c.id, ondelete="CASCADE"),
              nullable=False, primary_key=True),
    sa.Column("key", sa.String(), nullable=False, primary_key=True),
    # whether a loader should work on this key. False takes it out of the runs
    # without taking it off the table: it keeps its labels, its spans and whatever
    # data it already has, and update_keys goes on maintaining it -- including
    # removing it once keys_fn stops returning it. Set by hand only; nothing in
    # azalea writes it, so a key added or refreshed by update_keys arrives as True
    # and stays at whatever it was last set to.
    sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.true()),
)

dataset_key_labels_table = sa.Table(
    DATASET_KEY_LABELS_TABLE_NAME,
    metadata,
    sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
    sa.Column("dataset_id", sa.Integer(), nullable=False),
    sa.Column("key", sa.String(), nullable=False),
    sa.Column("label_name", sa.String(), nullable=False),
    sa.Column("label_value", sa.String(), nullable=False),
    sa.ForeignKeyConstraint(
        ["dataset_id", "key"],
        [dataset_keys_table.c.dataset_id, dataset_keys_table.c.key],
        ondelete="CASCADE",
    ),
    sa.UniqueConstraint("dataset_id", "key", "label_name", "label_value"),
)
