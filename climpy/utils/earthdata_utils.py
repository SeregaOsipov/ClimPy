def check_and_generate_earthdata_netrc(netrc_fp=None):
    '''
    See description in https://disc.gsfc.nasa.gov/information/howto?keywords=%22Earthdata%20Cloud%22&title=How%20to%20Directly%20Access%20MERRA-2%20Data%20from%20an%20S3%20Bucket%20with%20Python%20from%20a%20Cloud%20Environment
    :return:
    '''

    from netrc import netrc
    import os
    from getpass import getpass

    urs = 'urs.earthdata.nasa.gov'    # Earthdata URL to call for authentication
    prompts = ['Enter NASA Earthdata Login Username \n(or create an account at urs.earthdata.nasa.gov): ',
               'Enter NASA Earthdata Login Password: ']

    netrc_path = os.path.expanduser(netrc_fp or "~/.netrc")
    try:
        auth = netrc(netrc_path).authenticators(urs)
        if auth is not None:
            return
    except FileNotFoundError:
        pass

    username = getpass(prompt=prompts[0])
    password = getpass(prompt=prompts[1])
    entry = f"machine {urs} login {username} password {password}\n"
    need_leading_newline = os.path.exists(netrc_path) and os.path.getsize(netrc_path) > 0
    fd = os.open(netrc_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            if need_leading_newline:
                f.write("\n")
            f.write(entry)
    finally:
        os.chmod(netrc_path, 0o600)


def get_credentials_from_netrc(host='urs.earthdata.nasa.gov', netrc_fp=None):  # get the password from ~/.netrc
    from netrc import netrc
    import os

    netrc_path = os.path.expanduser(netrc_fp or "~/.netrc")
    auth = netrc(netrc_path).authenticators(host)
    if auth is None:
        raise KeyError(f"Credentials for {host!r} not found in {netrc_path}")
    username, _, password = auth
    return username, password


def open_xarray_dataset_at_earthdata(url):
    from pydap.client import open_url
    from pydap.cas.urs import setup_session
    import xarray as xr

    username, password = get_credentials_from_netrc()
    session = setup_session(username, password, check_url=url)
    pydap_ds = open_url(url, session=session)
    store = xr.backends.PydapDataStore(pydap_ds)
    ds = xr.open_dataset(store)

    return ds