bri.workflow
============

.. automodule:: bri.workflow

.. currentmodule:: bri.workflow

Computing and writing invariants
--------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   iter_invariants
   compute_invariants
   save_invariants
   invariant_columns
   EntryInvariants
   InvariantWriter

Reading invariant tables
------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   read_invariants
   list_structure_files
   chain_labels

Duplicate search
----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   find_duplicates
   iter_duplicates

Distance matrices, projections and plots
----------------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   compute_distance_matrix
   distance_table_to_matrix
   compute_invariant_stats
   scatter_projection
   plot_invariant_scatter
   comparison_plots
   plot_invariant_curves
   resolve_reference

Running work
------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   map_in_order
   failures_path

Constants
---------

.. autodata:: CHAIN_KEYS
.. autodata:: FAILURE_COLUMNS
.. autodata:: FAILURES_FILE
.. autodata:: DUPLICATE_COLUMNS
