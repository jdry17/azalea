import logging
from datetime import datetime
from typing import Optional, Collection

import click

logging.basicConfig(
    format="[%(asctime)s] %(levelname)-4s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO)


def _get_dataset_names(ctx, param, incomplete):
    from pytrade.data.postgres import sqlalchemy_engine
    from azalea.tables import datasets_table
    import sqlalchemy as sa

    with sqlalchemy_engine().connect() as conn:
        return conn.execute(
            sa.select(datasets_table.c.name).where(
                datasets_table.c.name.like(f"%{incomplete}%"))
        ).scalars().all()


@click.group()
def main():
    pass


@main.command()
@click.argument("name", nargs=1, type=str, shell_complete=_get_dataset_names)
@click.option("--key", "-k", type=str, multiple=True, default=())
@click.option("--force", "-f", is_flag=True, default=False)
@click.option("--profile", "-p", type=str)
def fix(name: str, key: Optional[Collection[str]] = None, force: bool = False,
        profile: Optional[str] = None):
    from pytrade.data.postgres import sqlalchemy_engine
    from azalea.datasets import fix_dataset

    keys = key if key else None

    with sqlalchemy_engine(profile=profile).begin() as conn:
        fix_dataset(conn, name, keys, force)


@main.command()
@click.argument("name", nargs=1, type=str, shell_complete=_get_dataset_names)
@click.option("--profile", "-p", type=str)
def rm(name: str, profile: Optional[str] = None):
    from azalea.datasets import delete_dataset, get_dataset_lib
    from pytrade.data.arctic import delete_lib
    from pytrade.data.postgres import sqlalchemy_engine

    print(f"This operation will completely delete the {name} dataset.")
    while True:
        res = input("Do you want to continue? [Y/n]")
        if res in ["N", "n"]:
            print("Aborted.")
            return
        if res in ["", "Y", "y"]:
            with sqlalchemy_engine(profile=profile).begin() as conn:
                # library = get_dataset_lib(name)
                delete_dataset(conn, name)
                # delete_lib(library)
            return


@main.command()
@click.argument("name", nargs=1, type=str, shell_complete=_get_dataset_names)
@click.option("--key", "-k", type=str, multiple=True, default=())
@click.option("--keep-spans", is_flag=True, default=False)
@click.option("--profile", "-p", type=str)
def wipe(name: str, key: Optional[Collection[str]], keep_spans: bool = False,
         profile: Optional[str] = None):
    from azalea.datasets import delete_dataset_spans, get_dataset, \
        get_dataset_lib
    from pytrade.data.arctic import delete_symbol
    from pytrade.data.postgres import sqlalchemy_engine
    from azalea.datasets import get_spanned_keys
    import fnmatch

    with sqlalchemy_engine(profile=profile).begin() as conn:
        # TODO: add start and end time args
        patterns = key
        all_keys = get_spanned_keys(conn, name)
        if not patterns:
            keys = all_keys
            message = f"This operation will delete all keys from the {name} dataset"
        else:
            keys = []
            for p in patterns:
                keys.extend(fnmatch.filter(all_keys, p))
            message = (f"This operation will delete the following keys from the"
                       f" {name} dataset: {', '.join(keys)}.")

        print(message)
        while True:
            res = input("Do you want to continue? [Y/n]")
            if res in ["N", "n"]:
                print("Aborted.")
                return
            if res in ["", "Y", "y"]:
                dataset = get_dataset(conn, name)
                # library = get_dataset_lib(name)
                # for key in keys:
                #     delete_symbol(library, key, profile=profile)
                if keys and not keep_spans:
                    delete_dataset_spans(conn, dataset["id"], keys)
                print(f"Deleted {len(keys)} keys")
                return


@main.command()
@click.argument("name", nargs=1, type=str)
@click.option("--profile", "-p", type=str)
def create(name: str, profile: Optional[str] = None):
    from azalea.datasets import create_dataset
    from pytrade.data.postgres import sqlalchemy_engine

    with sqlalchemy_engine(profile=profile).begin() as conn:
        create_dataset(conn, name)


@main.command()
@click.option("--profile", "-p", type=str)
def ls(profile: Optional[str] = None):
    """
    List datasets.
    """
    logging.disable()

    from pytrade.data.postgres import sqlalchemy_engine
    from pytrade.utils.pandas import tabulate
    import pandas as pd

    with sqlalchemy_engine(profile=profile).begin() as conn:
        datasets = pd.read_sql("""
            SELECT d.*, c.keys FROM datasets d
            LEFT JOIN
            (SELECT dataset_id,
            COUNT(*) as keys
            from dataset_keys
            GROUP BY dataset_id) c
            ON (d.id = c.dataset_id)
            """, con=conn.connection)

    print(tabulate(datasets))


@main.command()
@click.argument("name", nargs=1, type=str, shell_complete=_get_dataset_names)
@click.option("--key", "-k", type=str, multiple=True, default=())
@click.option("--coverage-start-time", type=click.DateTime(formats=["%Y-%m-%d"]),
              help="Must be in UTC.")
@click.option("--coverage-end-time", type=click.DateTime(formats=["%Y-%m-%d"]),
              help="Must be in UTC.", default=None)
@click.option("--profile", "-p", type=str)
def status(name: str, key: str, coverage_start_time: datetime,
           coverage_end_time: datetime, profile: Optional[str] = None):
    from pytrade.data.postgres import sqlalchemy_engine
    from azalea.datasets import get_status
    from pytrade.utils.pandas import tabulate
    from azalea.datasets import get_dataset_id

    keys = key if key else None

    with sqlalchemy_engine(profile=profile).begin() as conn:
        dataset_id = get_dataset_id(conn, name)
        status = get_status(conn, dataset_id, keys,
                            coverage_start_time=coverage_start_time,
                            coverage_end_time=coverage_end_time)
        status["coverage"] = status["coverage"].round(2)

    print(tabulate(status.reset_index()))


if __name__ == "__main__":
    main()
