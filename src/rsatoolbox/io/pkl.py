"""
saving to and reading from pickle files
"""
from __future__ import annotations
from typing import Union, Dict, IO
try:  # drop:py37 (backport)
    from importlib.metadata import version
except ModuleNotFoundError:
    from importlib_metadata import version
import pickle


def write_dict_pkl(fhandle: Union[str, IO], dictionary: Dict) ->None:
    """ writes a nested dictionary containing strings & arrays as data into
    a pickle file

    Args:
        file: a filename or opened writable file
        dictionary(dict): the dict to be saved

    """
    close_file = False
    if isinstance(fhandle, str):
        fhandle = open(fhandle, 'wb')
        close_file = True
    
    pickle.dump(dictionary, fhandle)
    
    if close_file:
        fhandle.close()


def read_dict_pkl(fhandle: Union[str, IO]) -> Dict:
    """ writes a nested dictionary containing strings & arrays as data into
    a pickle file

    Args:
        file: a filename or opened readable file

    Returns:
        dictionary(dict): the loaded dict


    """
    if isinstance(fhandle, str):
        fhandle = open(fhandle, 'rb')
    data = pickle.load(fhandle)
    return data
