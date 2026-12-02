API reference
=============

The modules of bri, by topic. Most work starts from the classes of
:mod:`bri.structure`: :class:`~bri.structure.ProteinEntry` loads a structure
and :class:`~bri.structure.ProteinChain` computes the invariants of a chain.
:mod:`bri.workflow` holds the functions behind the ``bri`` commands.

Structures
----------

.. toctree::
   :maxdepth: 1

   bri.structure
   bri.structure.util
   bri.structure.ccd

Invariants
----------

.. toctree::
   :maxdepth: 1

   bri.invariant
   bri.invariant_compare

Cleaning
--------

.. toctree::
   :maxdepth: 1

   bri.filter
   bri.clash_filter

Workflows
---------

.. toctree::
   :maxdepth: 1

   bri.workflow
   bri.entry_lists

Mathematics
-----------

.. toctree::
   :maxdepth: 1

   bri.base
