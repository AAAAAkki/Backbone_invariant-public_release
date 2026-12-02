{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :members:

   {% set own = methods | reject("in", inherited_members) | reject("equalto", "__init__") | list %}
   {% if own %}
   .. rubric:: Methods

   .. autosummary::
      :nosignatures:
   {% for item in own %}
      ~{{ name }}.{{ item }}
   {%- endfor %}
   {% endif %}
