# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
sys.path.insert(0, os.path.abspath('.'))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# -- General configuration ------------------------------------------------

extensions = [
    'sphinx.ext.autosummary',
    'sphinx.ext.autodoc',
    'sphinx.ext.coverage',
    'sphinx.ext.doctest',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'sphinx.ext.napoleon',
    'sphinx.ext.todo',
    'sphinx.ext.viewcode',
    'sphinx.ext.ifconfig'
]

autosummary_generate = True

nitpick_ignore = [
    ('py:meth', 'dimod.Scoped'),
    ('py:class', 'callable'),
    ('py:class', 'child_sampler'),
    ('py:class', 'dimod.BQM'),
    ('py:class', 'dimod.BinaryQuadraticModel'),
    ('py:obj', 'dimod.BinaryQuadraticModel'),
    ('py:class', 'dwave.preprocessing.composites.ScaleComposite'),
    ('py:meth', 'dwave.system.samplers.dwave_sampler.DWaveSampler.close'),
    ('py:meth', 'dwave.system.samplers.dwave_sampler.DWaveSampler.sample_ising'),
    ('py:meth', 'dwave.system.samplers.dwave_sampler.DWaveSampler.sample_qubo'),
    ('py:attr', 'dwave.system.samplers.dwave_sampler.DWaveSampler.nodelist'),
    ('py:attr', 'dwave.system.samplers.dwave_sampler.DWaveSampler.edgelist'),
    ('py:exc', 'dwave.system.exceptions.FailoverCondition'),
    ('py:exc', 'dwave.system.exceptions.RetryCondition'),
    ('py:class', 'dwave.system.samplers.leap_hybrid_sampler._ScopedSamplerMixin'),
    ('py:class', 'optional'),
    ('py:class', 'dwave.system.samplers.leap_hybrid_sampler.ScopedSamplerMixin'),
    ('py:obj', 'edgelist'),
    ('py:attr', 'edgelist'),
    ('py:meth', 'edgelist'),
    ('py:class', 'edgelist'),
    ('py:class', 'ints'),
    ('py:class', 'iterable/NetworkX Graph'),
    ('py:class', 'SampleResult'),
]

nitpick_ignore_regex = [
    ('py:class', r'(?:^default(?:[ =].*)?$|^[a-z][a-z0-9_-]*$|.*[ /,=/{},()\[\]\'"].*|^[+-]?\d+(?:\.\d+)?(?:\s.*)?$)'),
    ('py:obj', r'^dwave\.embedding\.EmbeddedStructure\..+$'),
    ('py:class', r'^numpy\._typing\._array_like\.ArrayLike$'),
    ('py:class', r'^numpy\.float64$'),
]

nitpicky = True
suppress_warnings = ['ref.python']

# The suffix(es) of source filenames.
source_suffix = {'.rst': 'restructuredtext'}

master_doc = 'index'

# General information about the project.
project = u'dwave-system'
copyright = u'2018, D-Wave Systems Inc'
author = u'D-Wave Systems Inc'

import dwave.system.package_info
version = dwave.system.package_info.__version__
release = dwave.system.package_info.__version__

language = "en"

add_module_names = False

exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'sdk_index.rst',
                    'README.rst',]

linkcheck_retries = 2
linkcheck_anchors = False
linkcheck_ignore = [r'https://cloud.dwavesys.com/leap',  # redirects, many checks
                    r'https://www.jstor.org/stable',
                    r'https://doi.org/']

pygments_style = 'sphinx'

todo_include_todos = True

modindex_common_prefix = ['dwave-system.']

doctest_global_setup = """
import dimod
from dwave.embedding import *

from unittest.mock import Mock
from dwave.system.testing import MockDWaveSampler
import dwave.system
dwave.system.DWaveSampler = Mock()
dwave.system.DWaveSampler.side_effect = MockDWaveSampler
from dwave.system import *
"""

# -- Options for HTML output ----------------------------------------------
html_theme = 'pydata_sphinx_theme'
html_theme_options = {
    "collapse_navigation": True,
    "show_prev_next": False,
}
html_sidebars = {"**": ["search-field", "sidebar-nav-bs"]}  # remove ads

intersphinx_mapping = {'python': ('https://docs.python.org/3', None),
    'networkx': ('https://networkx.org/documentation/stable/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'dwave': ('https://docs.dwavequantum.com/en/latest/', None),
    }

# global substitutions
rst_epilog = """
.. |array-like| replace:: array-like
.. _array-like: https://numpy.org/devdocs/glossary.html#term-array_like
.. |adv2| unicode:: Advantage2
"""